#ifndef LADYBUG_PARALLEL_H
#define LADYBUG_PARALLEL_H

#include <omp.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ladybug {

// In-place exclusive prefix sum: data[i] becomes the sum of data[0..i).
// Returns the total. Parallel two-pass block scan; the blocks are sized from
// the team OpenMP actually provides, so it is correct under OMP_THREAD_LIMIT,
// OMP_DYNAMIC or nesting.
template <typename T> T ExclusiveScanInPlace(T *data, size_t n) {
  if (n == 0) {
    return T{};
  }
  if (n < (size_t{1} << 16) || omp_get_max_threads() == 1) {
    T running{};
    for (size_t i = 0; i < n; ++i) {
      T value = data[i];
      data[i] = running;
      running += value;
    }
    return running;
  }
  std::vector<T> block_sums;
  T total{};
#pragma omp parallel
  {
    const size_t threads = static_cast<size_t>(omp_get_num_threads());
    const size_t t = static_cast<size_t>(omp_get_thread_num());
#pragma omp single
    block_sums.assign(threads + 1, T{});
    // (implicit barrier after single)
    const size_t block = (n + threads - 1) / threads;
    const size_t lo = std::min(n, t * block);
    const size_t hi = std::min(n, lo + block);
    T sum{};
    for (size_t i = lo; i < hi; ++i) {
      sum += data[i];
    }
    block_sums[t + 1] = sum;
#pragma omp barrier
#pragma omp single
    {
      for (size_t b = 0; b < threads; ++b) {
        block_sums[b + 1] += block_sums[b];
      }
      total = block_sums[threads];
    }
    T running = block_sums[t];
    for (size_t i = lo; i < hi; ++i) {
      T value = data[i];
      data[i] = running;
      running += value;
    }
  }
  return total;
}

// Visits indices i in [0, count) that have key_of(i) >= 0, executing emit(i)
// in parallel across key buckets while strictly preserving ascending i order for
// every distinct key.
template <typename KeyFn, typename EmitFn>
void ParallelBucketedForEach(size_t count, size_t num_keys, size_t max_passes, KeyFn &&key_of,
                             EmitFn &&emit) {
  if (count == 0 || num_keys == 0) {
    return;
  }
  const int threads = omp_get_max_threads();
  if (count < (size_t{1} << 16) || threads <= 1) {
    for (size_t i = 0; i < count; ++i) {
      if (key_of(i) >= 0) {
        emit(i);
      }
    }
    return;
  }

  const size_t num_threads = static_cast<size_t>(threads);
  const size_t num_passes = std::min(max_passes, num_keys);
  const size_t num_buckets = std::min(num_keys, num_threads * num_passes);
  std::vector<size_t> counts(num_threads * num_buckets, 0);

#pragma omp parallel num_threads(threads)
  {
    const size_t tid = static_cast<size_t>(omp_get_thread_num());
    const size_t lo = (count * tid) / num_threads;
    const size_t hi = (count * (tid + 1)) / num_threads;
    size_t *local = counts.data() + tid * num_buckets;
    for (size_t i = lo; i < hi; ++i) {
      int32_t k = key_of(i);
      if (k >= 0) {
        size_t b = (static_cast<uint64_t>(k) * num_buckets) / num_keys;
        local[b]++;
      }
    }
  }

  const size_t pass_buckets = (num_buckets + num_passes - 1) / num_passes;
  std::vector<size_t> bucket_start(num_buckets + 1, 0);
  std::vector<size_t> write_pos(num_threads * num_buckets, 0);
  std::vector<size_t> pass_idx;

  for (size_t p = 0; p < num_passes; ++p) {
    const size_t b_lo = p * pass_buckets;
    const size_t b_hi = std::min(num_buckets, b_lo + pass_buckets);
    if (b_lo >= b_hi) {
      break;
    }
    size_t pass_total = 0;
    for (size_t b = b_lo; b < b_hi; ++b) {
      bucket_start[b] = pass_total;
      for (size_t t = 0; t < num_threads; ++t) {
        write_pos[t * num_buckets + b] = pass_total;
        pass_total += counts[t * num_buckets + b];
      }
    }
    bucket_start[b_hi] = pass_total;
    if (pass_total == 0) {
      continue;
    }
    pass_idx.resize(pass_total);
    size_t *pidx = pass_idx.data();

#pragma omp parallel num_threads(threads)
    {
      const size_t tid = static_cast<size_t>(omp_get_thread_num());
      const size_t lo = (count * tid) / num_threads;
      const size_t hi = (count * (tid + 1)) / num_threads;
      size_t *pos = write_pos.data() + tid * num_buckets;
      for (size_t i = lo; i < hi; ++i) {
        int32_t k = key_of(i);
        if (k >= 0) {
          size_t b = (static_cast<uint64_t>(k) * num_buckets) / num_keys;
          if (b >= b_lo && b < b_hi) {
            pidx[pos[b]++] = i;
          }
        }
      }
    }

#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t b = b_lo; b < b_hi; ++b) {
      const size_t end = bucket_start[b + 1];
      for (size_t idx = bucket_start[b]; idx < end; ++idx) {
        emit(pidx[idx]);
      }
    }
  }
}

} // namespace ladybug

#endif // LADYBUG_PARALLEL_H
