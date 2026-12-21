// F32 (src0) op BF16 (src1) -> F32 on the CPU backend, for ADD/SUB/MUL/DIV, against values computed here.
//
// test-backend-ops uses the CPU as its reference, so on the CPU it only shows that a case runs. This test checks the
// numbers: every element must equal a[i] op float(b[broadcast(i)]) exactly (the kernel widens the BF16 operand and
// applies the F32 op). It also checks that the CPU's supports_op accepts the combination: before the F32 + BF16 kernel
// the CPU refused it, so a model with a BF16 bias added to an F32 activation (the glm5-next / hy-v4 k-pool position
// bias, engine#3849) found no buffer type for that weight.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct op_case {
    const char * name;
    ggml_tensor * (*make)(ggml_context *, ggml_tensor *, ggml_tensor *);
    float (*ref)(float, float);
};

static int run(const op_case & oc, const int64_t ne_b[4], const int64_t nr[4], ggml_backend_t backend, std::mt19937 & rng) {
    int64_t ne_a[4];
    for (int d = 0; d < 4; ++d) {
        ne_a[d] = ne_b[d] * nr[d];
    }

    ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F32,  4, ne_a);
    ggml_tensor * b = ggml_new_tensor(ctx, GGML_TYPE_BF16, 4, ne_b);
    ggml_tensor * out = oc.make(ctx, a, b);

    char shape[128];
    snprintf(shape, sizeof(shape), "a=[%lld,%lld,%lld,%lld] b=[%lld,%lld,%lld,%lld]",
             (long long) ne_a[0], (long long) ne_a[1], (long long) ne_a[2], (long long) ne_a[3],
             (long long) ne_b[0], (long long) ne_b[1], (long long) ne_b[2], (long long) ne_b[3]);

    if (out->type != GGML_TYPE_F32) {
        printf("FAIL %s %s: result type %s, expected f32\n", oc.name, shape, ggml_type_name(out->type));
        ggml_free(ctx);
        return 1;
    }
    if (!ggml_backend_supports_op(backend, out)) {
        // not computed: the kernel would abort on an unsupported combination
        printf("FAIL %s %s: the CPU backend does not support f32 %s bf16 -> f32\n", oc.name, shape, oc.name);
        ggml_free(ctx);
        return 1;
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    const int64_t na = ggml_nelements(a);
    const int64_t nb = ggml_nelements(b);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> av(na), bf(nb);
    std::vector<ggml_bf16_t> bv(nb);
    for (auto & x : av) {
        x = dist(rng);
    }
    for (int64_t i = 0; i < nb; ++i) {
        float x = dist(rng);
        if (std::fabs(x) < 0.25f) {
            x += x < 0 ? -0.25f : 0.25f;   // keep DIV away from tiny divisors
        }
        bv[i] = ggml_fp32_to_bf16(x);
        bf[i] = ggml_bf16_to_fp32(bv[i]);
    }
    ggml_backend_tensor_set(a, av.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        printf("FAIL %s %s: graph compute failed\n", oc.name, shape);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return 1;
    }

    std::vector<float> got(na);
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

    int64_t bad = 0;
    for (int64_t i3 = 0; i3 < ne_a[3]; ++i3)
    for (int64_t i2 = 0; i2 < ne_a[2]; ++i2)
    for (int64_t i1 = 0; i1 < ne_a[1]; ++i1)
    for (int64_t i0 = 0; i0 < ne_a[0]; ++i0) {
        const int64_t ia = ((i3 * ne_a[2] + i2) * ne_a[1] + i1) * ne_a[0] + i0;
        const int64_t ib = (((i3 % ne_b[3]) * ne_b[2] + (i2 % ne_b[2])) * ne_b[1] + (i1 % ne_b[1])) * ne_b[0] + (i0 % ne_b[0]);
        const float want = oc.ref(av[ia], bf[ib]);
        if (got[ia] != want) {
            if (bad < 3) {
                printf("  %s %s: [%lld] got %.9g want %.9g\n", oc.name, shape, (long long) ia, got[ia], want);
            }
            ++bad;
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    if (bad) {
        printf("FAIL %s %s: %lld of %lld elements differ\n", oc.name, shape, (long long) bad, (long long) na);
        return 1;
    }
    printf("ok   %s %s: %lld elements exact\n", oc.name, shape, (long long) na);
    return 0;
}

int main() {
    // through the registry: with GGML_BACKEND_DL the CPU backend is a loaded module, not part of ggml
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        printf("FAIL: no CPU backend\n");
        return 1;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_n_threads) {
        set_n_threads(backend, 4);
    }

    const op_case ops[] = {
        { "ADD", ggml_add, [](float x, float y) { return x + y; } },
        { "SUB", ggml_sub, [](float x, float y) { return x - y; } },
        { "MUL", ggml_mul, [](float x, float y) { return x * y; } },
        { "DIV", ggml_div, [](float x, float y) { return x / y; } },
    };
    // the shapes of the test-backend-ops rows: same shape, broadcast in every dim, a row bias over 32 rows; plus the
    // k-pool bias shape itself ([128, 4] added over 6 tokens)
    const int64_t shapes[][2][4] = {
        { { 10, 5, 4, 3 }, { 1, 1, 1, 1 } },
        { { 10, 5, 4, 3 }, { 2, 2, 2, 2 } },
        { { 5120, 1, 1, 1 }, { 1, 32, 1, 1 } },
        { { 128, 4, 1, 1 }, { 1, 1, 6, 1 } },
    };

    std::mt19937 rng(3849);
    int fails = 0;
    for (const auto & oc : ops) {
        for (const auto & s : shapes) {
            fails += run(oc, s[0], s[1], backend, rng);
        }
    }
    ggml_backend_free(backend);

    printf("%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
