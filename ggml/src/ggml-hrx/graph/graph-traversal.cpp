#include "graph-traversal.h"

#include "ggml-backend.h"

#include <algorithm>
#include <map>
#include <set>
#include <vector>

namespace ggml::hrx {
namespace {

struct AliasRange {
    const void * buffer = nullptr;
    uintptr_t    begin  = 0;
    uintptr_t    end    = 0;
};

// ops whose output is another tensor's bytes seen through a different shape: they write nothing
static bool is_layout_only_op(ggml_op op) {
    switch (op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

static bool alias_range_of(const Value * value, const AliasTensorLookup & tensor_of, AliasRange & range) {
    if (value == nullptr || value->kind != ValueKind::External) {
        return false;
    }
    const ggml_tensor * tensor = tensor_of(*value);
    if (tensor == nullptr || tensor->data == nullptr) {
        return false;
    }
    if (tensor->buffer != nullptr && ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    const size_t bytes = ggml_nbytes(tensor);
    if (bytes == 0) {
        return false;
    }
    range.buffer = tensor->buffer;
    range.begin  = reinterpret_cast<uintptr_t>(tensor->data);
    range.end    = range.begin + bytes;
    return true;
}

static bool is_root_op(ggml_op op) {
    switch (op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_SSM_CONV:
            return true;
        default:
            return false;
    }
}

static bool is_fusable_followup_op(ggml_op op) {
    switch (op) {
        case GGML_OP_ADD:
        case GGML_OP_MUL:
            return true;
        default:
            return false;
    }
}

static void erase_ready(size_t node_index, std::set<size_t> & root_queue, std::set<size_t> & regular_queue) {
    root_queue.erase(node_index);
    regular_queue.erase(node_index);
}

static void add_ready_node(const GraphNode &         node,
                           size_t                    node_index,
                           const std::vector<bool> & selected,
                           std::set<size_t> &        root_queue,
                           std::set<size_t> &        regular_queue) {
    if (node_index >= selected.size() || selected[node_index]) {
        return;
    }
    if (is_root_op(node.op)) {
        root_queue.insert(node_index);
    } else {
        regular_queue.insert(node_index);
    }
}

static bool select_merge_candidate(const Graph &             graph,
                                   size_t                    selected_node,
                                   const std::vector<int> &  pending_inputs,
                                   const std::vector<bool> & selected,
                                   size_t &                  next_node) {
    const std::vector<GraphNode> & nodes = graph.nodes();
    if (selected_node >= nodes.size()) {
        return false;
    }

    bool   found      = false;
    size_t best_index = 0;
    for (const GraphNode * consumer : graph.index().consumers(nodes[selected_node].output)) {
        size_t consumer_index = 0;
        if (consumer == nullptr || !graph.index().node_index(consumer, consumer_index) ||
            consumer_index >= selected.size() || selected[consumer_index] || pending_inputs[consumer_index] != 0 ||
            !is_fusable_followup_op(consumer->op)) {
            continue;
        }
        if (!found || consumer_index < best_index) {
            found      = true;
            best_index = consumer_index;
        }
    }
    if (!found) {
        return false;
    }
    next_node = best_index;
    return true;
}

}  // namespace

std::vector<std::pair<size_t, size_t>> graph_alias_order_edges(const Graph & graph, const AliasTensorLookup & tensor_of) {
    struct Access {
        uintptr_t end;
        size_t    node;
    };
    using Key = std::pair<const void *, uintptr_t>;
    std::multimap<Key, Access>             accesses;   // every range a node so far has read or written, by start
    uintptr_t                              longest = 0;
    std::vector<std::pair<size_t, size_t>> edges;
    const std::vector<GraphNode> &         nodes = graph.nodes();
    const ValueMap &                       values = graph.values();

    for (size_t j = 0; j < nodes.size(); ++j) {
        const GraphNode & node = nodes[j];
        if (!node.compute || is_layout_only_op(node.op)) {
            continue;
        }
        AliasRange written;
        const bool writes = alias_range_of(values.find(node.output), tensor_of, written);
        if (writes) {
            const uintptr_t reach = written.begin > longest ? written.begin - longest : 0;
            const size_t    first = edges.size();
            auto            it    = accesses.lower_bound(Key{ written.buffer, reach });
            while (it != accesses.end() && it->first.first == written.buffer && it->first.second < written.end) {
                const bool overlaps  = it->second.end > written.begin;
                const bool contained = overlaps && it->first.second >= written.begin && it->second.end <= written.end;
                if (overlaps && it->second.node != j) {
                    edges.emplace_back(it->second.node, j);
                }
                // A range this write covers completely is superseded: whatever overlaps it later overlaps this write
                // too, and this node already waits for its reader or writer.
                it = contained ? accesses.erase(it) : std::next(it);
            }
            std::sort(edges.begin() + static_cast<std::ptrdiff_t>(first), edges.end());
            edges.erase(std::unique(edges.begin() + static_cast<std::ptrdiff_t>(first), edges.end()), edges.end());
        }
        for (ValueId input : node.inputs) {
            AliasRange read;
            if (input == node.output || !alias_range_of(values.find(input), tensor_of, read)) {
                continue;
            }
            accesses.emplace(Key{ read.buffer, read.begin }, Access{ read.end, j });
            longest = std::max(longest, read.end - read.begin);
        }
        if (writes) {
            accesses.emplace(Key{ written.buffer, written.begin }, Access{ written.end, j });
            longest = std::max(longest, written.end - written.begin);
        }
    }
    return edges;
}

uint64_t graph_alias_order_signature(const Graph & graph, const AliasTensorLookup & tensor_of) {
    const std::vector<std::pair<size_t, size_t>> edges = graph_alias_order_edges(graph, tensor_of);
    if (edges.empty()) {
        return 0;
    }
    uint64_t hash = 1469598103934665603ull;
    for (const auto & edge : edges) {
        for (uint64_t part : { static_cast<uint64_t>(edge.first), static_cast<uint64_t>(edge.second) }) {
            hash ^= part + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
        }
    }
    return hash == 0 ? 1 : hash;
}

GraphTraversalOrder GraphTraversalOrder::build(const Graph & graph) {
    return build(graph, {});
}

GraphTraversalOrder GraphTraversalOrder::build(const Graph &                                  graph,
                                               const std::vector<std::pair<size_t, size_t>> & also_ordered) {
    GraphTraversalOrder            result;
    const std::vector<GraphNode> & nodes = graph.nodes();
    result.nodes_.reserve(nodes.size());
    if (!graph.has_index()) {
        for (const GraphNode & node : nodes) {
            result.nodes_.push_back(&node);
        }
        return result;
    }

    std::vector<int> pending_inputs(nodes.size(), 0);
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (ValueId input : nodes[i].inputs) {
            // An in-place op lists its own destination as an input: the CPY of a ggml_cast, or of the empty logits
            // copy, has its dst as its own output value. That input is produced by this very node, so it must not
            // make the node wait for itself: counted, the node never became ready, the walk stopped there, and
            // everything downstream of it was appended in index order instead of dependency order. In index order
            // the root of a fused pattern can come before a projection the pattern reads (the L2_NORM of the
            // gated delta net before its gate MUL_MAT), which fails the graph (engine #1925). The scheduler's
            // node_inputs_are_available() makes the same exception.
            if (input == nodes[i].output) {
                continue;
            }
            if (graph.index().producer(input) != nullptr) {
                ++pending_inputs[i];
            }
        }
    }

    // Two nodes with no value in common can still share bytes: ggml-alloc reuses a tensor's slot for a later node's
    // output once its last reader has run in ggml's order. Taking a ready root (a MUL_MAT) ahead of an earlier regular
    // node (a DIV) then overwrote the DIV's input before the DIV ran (engine #4625, test-fp8 --kv: the V cache received
    // the K projection). Such a pair keeps ggml's order: the later node also waits for the earlier one.
    std::vector<std::vector<size_t>> alias_dependents(nodes.size());
    result.alias_order_edges_ = graph_alias_order_edges(graph, [](const Value & value) { return value.tensor; });
    for (const auto & edge : result.alias_order_edges_) {
        alias_dependents[edge.first].push_back(edge.second);
        ++pending_inputs[edge.second];
    }
    for (const auto & edge : also_ordered) {
        if (edge.first < nodes.size() && edge.second < nodes.size() && edge.first != edge.second) {
            alias_dependents[edge.first].push_back(edge.second);
            ++pending_inputs[edge.second];
        }
    }

    std::set<size_t>  root_queue;
    std::set<size_t>  regular_queue;
    std::vector<bool> selected(nodes.size(), false);
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (pending_inputs[i] == 0) {
            add_ready_node(nodes[i], i, selected, root_queue, regular_queue);
        }
    }

    bool   has_previous  = false;
    size_t previous_node = 0;
    while (result.nodes_.size() < nodes.size()) {
        size_t selected_index = 0;
        if (has_previous && select_merge_candidate(graph, previous_node, pending_inputs, selected, selected_index)) {
            erase_ready(selected_index, root_queue, regular_queue);
        } else if (!root_queue.empty()) {
            selected_index = *root_queue.begin();
            root_queue.erase(root_queue.begin());
        } else if (!regular_queue.empty()) {
            selected_index = *regular_queue.begin();
            regular_queue.erase(regular_queue.begin());
        } else {
            break;
        }

        if (selected[selected_index]) {
            continue;
        }
        selected[selected_index] = true;
        result.nodes_.push_back(&nodes[selected_index]);
        has_previous  = true;
        previous_node = selected_index;

        for (const GraphNode * consumer : graph.index().consumers(nodes[selected_index].output)) {
            size_t consumer_index = 0;
            if (consumer == nullptr || !graph.index().node_index(consumer, consumer_index) ||
                consumer_index >= pending_inputs.size() || selected[consumer_index]) {
                continue;
            }
            --pending_inputs[consumer_index];
            if (pending_inputs[consumer_index] == 0) {
                add_ready_node(*consumer, consumer_index, selected, root_queue, regular_queue);
            }
        }
        for (size_t dependent : alias_dependents[selected_index]) {
            if (selected[dependent]) {
                continue;
            }
            --pending_inputs[dependent];
            if (pending_inputs[dependent] == 0) {
                add_ready_node(nodes[dependent], dependent, selected, root_queue, regular_queue);
            }
        }
    }

    for (size_t i = 0; i < nodes.size(); ++i) {
        if (!selected[i]) {
            if (result.stalled_count_ == 0) {
                result.first_stalled_node_ = i;
            }
            ++result.stalled_count_;
            result.nodes_.push_back(&nodes[i]);
        }
    }
    return result;
}

}  // namespace ggml::hrx
