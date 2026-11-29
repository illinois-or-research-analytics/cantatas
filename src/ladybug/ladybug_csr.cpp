#include "ladybug/ladybug_csr.h"
#include "ladybug/ladybug_parallel.h"

#include <omp.h>

#include <cstring>
#include <stdexcept>

namespace ladybug {

BidirectionalCSR::BidirectionalCSR() {
  fwd_offsets_.Resize(1, 0);
  bwd_offsets_.Resize(1, 0);
}

void BidirectionalCSR::Reserve(size_t nodes, uint64_t edges) {
  fwd_offsets_.Reserve(nodes + 1);
  bwd_offsets_.Reserve(nodes + 1);
  fwd_targets_.Reserve(edges);
  bwd_sources_.Reserve(edges);
}

void BidirectionalCSR::Build(size_t num_nodes, std::span<const int32_t> src,
                             std::span<const int32_t> dst) {
  if (src.size() != dst.size()) {
    throw std::invalid_argument("BidirectionalCSR::Build: src/dst size mismatch");
  }
  const size_t m = src.size();
  num_nodes_ = num_nodes;
  fwd_offsets_.Clear();
  bwd_offsets_.Clear();
  fwd_offsets_.Resize(num_nodes + 1, 0);
  bwd_offsets_.Resize(num_nodes + 1, 0);

  uint64_t *fwd_off = fwd_offsets_.data();
  uint64_t *bwd_off = bwd_offsets_.data();
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < m; ++i) {
    __atomic_fetch_add(&fwd_off[src[i]], 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&bwd_off[dst[i]], 1, __ATOMIC_RELAXED);
  }
  ExclusiveScanInPlace(fwd_off, num_nodes + 1);
  ExclusiveScanInPlace(bwd_off, num_nodes + 1);

  fwd_targets_.Clear();
  bwd_sources_.Clear();
  fwd_targets_.ResizeUninitialized(m);
  bwd_sources_.ResizeUninitialized(m);

  // Placement walks the edge list in order so rows keep input order; the two
  // directions are filled concurrently.
#pragma omp parallel sections
  {
#pragma omp section
    {
      Column<uint64_t> cursor;
      cursor.ResizeUninitialized(num_nodes);
      std::memcpy(cursor.data(), fwd_off, num_nodes * sizeof(uint64_t));
      int32_t *targets = fwd_targets_.data();
      for (size_t i = 0; i < m; ++i) {
        targets[cursor[src[i]]++] = dst[i];
      }
    }
#pragma omp section
    {
      Column<uint64_t> cursor;
      cursor.ResizeUninitialized(num_nodes);
      std::memcpy(cursor.data(), bwd_off, num_nodes * sizeof(uint64_t));
      int32_t *sources = bwd_sources_.data();
      for (size_t i = 0; i < m; ++i) {
        sources[cursor[dst[i]]++] = src[i];
      }
    }
  }
}

void BidirectionalCSR::AppendRows(size_t count, std::span<const uint64_t> row_ptr,
                                  std::span<const int32_t> targets) {
  if (row_ptr.size() != count + 1) {
    throw std::invalid_argument("BidirectionalCSR::AppendRows: row_ptr must have count + 1 entries");
  }
  const uint64_t base = fwd_targets_.size();
  fwd_targets_.Append(targets);
  fwd_offsets_.Reserve(fwd_offsets_.size() + count);
  bwd_offsets_.Reserve(bwd_offsets_.size() + count);
  const uint64_t bwd_end = bwd_offsets_.back();
  for (size_t k = 1; k <= count; ++k) {
    fwd_offsets_.PushBack(base + row_ptr[k]);
    bwd_offsets_.PushBack(bwd_end);
  }
  num_nodes_ += count;
}

void BidirectionalCSR::MergeInEdges(std::span<const int32_t> sources,
                                    std::span<const int32_t> targets) {
  if (sources.size() != targets.size()) {
    throw std::invalid_argument("BidirectionalCSR::MergeInEdges: size mismatch");
  }
  const size_t n = num_nodes_;
  const size_t m = targets.size();
  if (m == 0) {
    return;
  }

  // 1. Count new in-edges per node.
  Column<uint32_t> added;
  added.Resize(n, 0);
  uint32_t *added_ptr = added.data();
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < m; ++i) {
    __atomic_fetch_add(&added_ptr[targets[i]], 1u, __ATOMIC_RELAXED);
  }

  // 2. New offsets.
  Column<uint64_t> new_offsets;
  new_offsets.ResizeUninitialized(n + 1);
  const uint64_t *old_off = bwd_offsets_.data();
#pragma omp parallel for schedule(static)
  for (size_t v = 0; v < n; ++v) {
    new_offsets[v] = (old_off[v + 1] - old_off[v]) + added_ptr[v];
  }
  new_offsets[n] = 0;
  ExclusiveScanInPlace(new_offsets.data(), n + 1);

  // 3. Relocate existing rows right-to-left in-place using a bounded staging
  //    buffer (avoids allocating a full second copy of bwd_sources_).
  const uint64_t old_m = bwd_sources_.size();
  bwd_sources_.ResizeUninitialized(old_m + m);
  int32_t *data = bwd_sources_.data();
  const uint64_t *new_off = new_offsets.data();

  if (old_m > 0) {
    constexpr uint64_t kChunkEdges = uint64_t{16} << 20; // ~64 MB staging buffer
    std::vector<size_t> bounds;
    bounds.push_back(0);
    uint64_t acc = 0;
    for (size_t v = 0; v < n; ++v) {
      uint64_t len = old_off[v + 1] - old_off[v];
      if (acc > 0 && acc + len > kChunkEdges) {
        bounds.push_back(v);
        acc = 0;
      }
      acc += len;
    }
    bounds.push_back(n);

    std::vector<int32_t> tmp;
    for (size_t c = bounds.size() - 1; c-- > 0;) {
      const size_t r_lo = bounds[c];
      const size_t r_hi = bounds[c + 1];
      const uint64_t chunk_start = old_off[r_lo];
      const uint64_t chunk_end = old_off[r_hi];
      const size_t chunk_len = static_cast<size_t>(chunk_end - chunk_start);
      if (chunk_len == 0) {
        continue;
      }
      // If nothing up through r_hi received new edges, rows <= r_hi did not shift.
      if (new_off[r_hi] == chunk_end) {
        break;
      }
      if (tmp.size() < chunk_len) {
        tmp.resize(chunk_len);
      }
      if (chunk_len >= (size_t{1} << 18)) {
        constexpr size_t kBlock = size_t{1} << 16;
        const size_t blocks = (chunk_len + kBlock - 1) / kBlock;
#pragma omp parallel for schedule(static)
        for (size_t b = 0; b < blocks; ++b) {
          size_t off = b * kBlock;
          size_t len = std::min(kBlock, chunk_len - off);
          std::memcpy(tmp.data() + off, data + chunk_start + off, len * sizeof(int32_t));
        }
      } else {
        std::memcpy(tmp.data(), data + chunk_start, chunk_len * sizeof(int32_t));
      }
#pragma omp parallel for schedule(dynamic, 1024)
      for (size_t v = r_lo; v < r_hi; ++v) {
        uint64_t len = old_off[v + 1] - old_off[v];
        if (len > 0) {
          std::memcpy(data + new_off[v], tmp.data() + (old_off[v] - chunk_start),
                      len * sizeof(int32_t));
        }
      }
    }
  }

  // 4. Append new in-edges after each row's existing entries, preserving input order.
#pragma omp parallel for schedule(static)
  for (size_t v = 0; v < n; ++v) {
    added_ptr[v] = static_cast<uint32_t>(old_off[v + 1] - old_off[v]);
  }
  ParallelBucketedForEach(
      m, n, 8, [&](size_t i) { return targets[i]; },
      [&](size_t i) {
        int32_t v = targets[i];
        data[new_off[v] + added_ptr[v]++] = sources[i];
      });

  bwd_offsets_ = std::move(new_offsets);
}

void BidirectionalCSR::SyncNodeCountFromColumns() {
  if (fwd_offsets_.size() == 0 || bwd_offsets_.size() != fwd_offsets_.size()) {
    throw std::runtime_error("BidirectionalCSR: inconsistent offset columns");
  }
  num_nodes_ = fwd_offsets_.size() - 1;
  if (fwd_offsets_.back() != fwd_targets_.size() || bwd_offsets_.back() != bwd_sources_.size()) {
    throw std::runtime_error("BidirectionalCSR: offsets do not match edge columns");
  }
}

} // namespace ladybug
