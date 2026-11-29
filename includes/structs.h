#ifndef STRUCTS_H
#define STRUCTS_H

#include <span>

// Per-node preference components for the current year. Values are stored as
// float (16 bytes/node vs 32 bytes/node for double, saving 16 GB at 1B nodes)
// while candidate normalization accumulates in double.
struct alignas(16) NodeScoreComponents {
  float pa = 0.0f;  // preferential attachment (in-degree)
  float fit = 0.0f; // fitness
  float na = 0.0f;  // number of authors
  float ar = 0.0f;  // author reputation (h-index)
};

struct NodeMetrics {
  std::span<const NodeScoreComponents> components;
};

struct AgentWeights {
  double pa_weight;
  double fit_weight;
  double num_authors_weight;
  double author_reputation_weight;
};

#endif
