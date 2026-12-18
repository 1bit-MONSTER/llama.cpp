#pragma once

#include "graph.h"

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace ggml::hrx {

// Which tensor backs a value right now. The graph's own Value::tensor at schedule time; the current graph's tensor
// when a cached program is matched against another graph instance.
using AliasTensorLookup = std::function<const ggml_tensor *(const Value &)>;

// Ordering constraints that the value dependencies do not carry: (first, second) node indices, first < second, where
// |second| writes bytes that |first| reads or writes. ggml-alloc gives two distinct tensors the same bytes once the
// first one is dead IN GGML'S NODE ORDER, so the pair has no ValueId in common and still must not be swapped. Only
// external values count (a transient value lives in HRX's own arena, not in the tensor's bytes), weights are never
// written, and a tensor with no data yet (a reserve or a capability probe) constrains nothing.
std::vector<std::pair<size_t, size_t>> graph_alias_order_edges(const Graph & graph, const AliasTensorLookup & tensor_of);
// A hash of those edges; 0 when there are none.
uint64_t graph_alias_order_signature(const Graph & graph, const AliasTensorLookup & tensor_of);

class GraphTraversalOrder {
  public:
    GraphTraversalOrder() = default;

    static GraphTraversalOrder build(const Graph & graph);
    // The same order with further (earlier, later) pairs to keep: the scheduler adds one when a root can only be
    // matched after another node has run (DispatchMatch::alias_blocked). A pair that would make a cycle shows up as
    // stalled_count() != 0.
    static GraphTraversalOrder build(const Graph & graph, const std::vector<std::pair<size_t, size_t>> & also_ordered);

    const std::vector<const GraphNode *> & nodes() const { return nodes_; }

    // graph_alias_order_edges() of the graph this order was built for. The order honours them for the nodes it
    // visits; a match that covers further nodes has to honour them itself (DispatchMatchContext::alias_order_edges).
    const std::vector<std::pair<size_t, size_t>> & alias_order_edges() const { return alias_order_edges_; }

    // Nodes the dependency walk never reached, because an input of theirs never became available (a cycle, or a
    // node that waits for itself). They are appended in index order, which is a valid execution order but not the
    // one fused patterns are matched in: a pattern's root can then come before a node the pattern reads. Zero for
    // every graph llama.cpp builds today; engine #1925 was a non-zero count nobody could see.
    size_t stalled_count() const { return stalled_count_; }
    // index of the first such node; meaningful only when stalled_count() is not zero
    size_t first_stalled_node() const { return first_stalled_node_; }

  private:
    std::vector<const GraphNode *> nodes_;
    std::vector<std::pair<size_t, size_t>> alias_order_edges_;
    size_t                         stalled_count_      = 0;
    size_t                         first_stalled_node_ = 0;
};

}  // namespace ggml::hrx
