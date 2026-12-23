// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// poolside/Laguna-XS-2.1 generation_config.json sets
// "default_chat_template_kwargs": {"enable_thinking": true}, and its README says
// "Reasoning is on by default; pass enable_thinking=False to skip the <think>
// block" (README.md:206,342,405). The template itself reads
// `enable_thinking | default(false)`, so the fork's Laguna-XS-2.1 template must
// default the switch to true (as the Laguna-S-2.1 template already does).
// This test renders the fork template with no enable_thinking variable and
// checks the generation prompt opens <think>; explicit false must still close it.

#include "json.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/caps.h"

#include <cstdio>
#include <fstream>
#include <string>

using json = common_json;

static std::string render_template(const std::string & src, const json & input) {
    jinja::lexer lexer;
    auto lexer_res = lexer.tokenize(src);
    jinja::program ast = jinja::parse_from_tokens(lexer_res);
    jinja::caps_get(ast);

    jinja::context ctx(src);
    jinja::global_from_json(ctx, input, false);
    jinja::runtime runtime(ctx);
    const jinja::value results = runtime.execute(ast);
    auto parts = jinja::runtime::gather_string_parts(results);
    return parts->as_string().str();
}

static std::string assistant_tail(const std::string & rendered) {
    const size_t pos = rendered.rfind("<assistant>");
    if (pos == std::string::npos) {
        return "(no <assistant>)";
    }
    return rendered.substr(pos);
}

static bool assistant_tail_has(const std::string & rendered, const std::string & tag) {
    const size_t pos = rendered.rfind("<assistant>");
    if (pos == std::string::npos) {
        return false;
    }
    // Allow formatting whitespace between <assistant> and the think delimiter
    // (the old v4 template rendered "<assistant>\n</think>"; the v8 template
    // renders "<assistant></think>").
    size_t p = rendered.find(tag, pos + std::string("<assistant>").size());
    if (p == std::string::npos) {
        return false;
    }
    for (size_t i = pos + std::string("<assistant>").size(); i < p; ++i) {
        if (rendered[i] != '\n' && rendered[i] != ' ' && rendered[i] != '\t' && rendered[i] != '\r') {
            return false;
        }
    }
    return true;
}

int main() {
    std::ifstream in("models/templates/poolside-Laguna-XS-2.1.jinja", std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "FAIL: cannot open models/templates/poolside-Laguna-XS-2.1.jinja (run from repo root)\n");
        return 1;
    }
    std::string src((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    json input = {
        { "messages", json::array({ json{ { "role", "user" }, { "content", "Hello" } } }) },
        { "add_generation_prompt", true },
    };

    int failed = 0;

    // no enable_thinking supplied: authors' default is thinking ON
    const std::string def_rendered = render_template(src, input);
    if (!assistant_tail_has(def_rendered, "<think>")) {
        std::fprintf(stderr, "FAIL laguna-default-thinking: default generation prompt is '%s', expected <think>\n",
                     assistant_tail(def_rendered).c_str());
        failed++;
    }

    // explicit false must still render thinking OFF
    json off_input = input;
    off_input["enable_thinking"] = false;
    const std::string off_rendered = render_template(src, off_input);
    if (!assistant_tail_has(off_rendered, "</think>")) {
        std::fprintf(stderr, "FAIL laguna-default-thinking: enable_thinking=false generation prompt is '%s', expected </think>\n",
                     assistant_tail(off_rendered).c_str());
        failed++;
    }

    // explicit true must render thinking ON
    json on_input = input;
    on_input["enable_thinking"] = true;
    const std::string on_rendered = render_template(src, on_input);
    if (!assistant_tail_has(on_rendered, "<think>")) {
        std::fprintf(stderr, "FAIL laguna-default-thinking: enable_thinking=true generation prompt is '%s', expected <think>\n",
                     assistant_tail(on_rendered).c_str());
        failed++;
    }

    std::fprintf(stderr, "%s\n", failed == 0 ? "OK" : "FAIL");
    return failed == 0 ? 0 : 1;
}
