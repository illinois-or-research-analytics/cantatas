#include "ladybug/ladybug_authors.h"
#include "ladybug/ladybug_column.h"
#include "ladybug/ladybug_parallel.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace ladybug {

void AuthorRegistry::PrepareYear(int current_year) {
  if (cached_year_ == current_year && active_end_.size() == buckets_.size()) {
    return;
  }
  const bool incremental =
      (current_year > cached_year_) && (active_end_.size() == buckets_.size());
  if (!incremental) {
    active_end_.resize(buckets_.size());
  }
  for (size_t k = 0; k < buckets_.size(); ++k) {
    auto &b = buckets_[k];
    size_t limit = incremental ? std::min(active_end_[k], b.size()) : b.size();
    size_t write = 0;
    for (size_t i = 0; i < limit; ++i) {
      int32_t a = b[i];
      if (current_year - birth_year_[a] < max_lifetime_) {
        if (write != i) {
          std::swap(b[write], b[i]);
        }
        ++write;
      }
    }
    active_end_[k] = write;
  }
  cached_year_ = current_year;
}

int32_t AuthorRegistry::NextAuthor(int current_year, pcg32 &rng) {
  PrepareYear(current_year);
  const size_t one_paper = Bucket(1).size();
  bool found_valid_place = false;
  size_t proposed = 2;

  while (true) {
    double denom = (lotka_exponent_ == 2)
                       ? static_cast<double>(proposed) * static_cast<double>(proposed)
                       : std::pow(static_cast<double>(proposed), lotka_exponent_);
    long expected = std::lround(static_cast<double>(one_paper) / denom);
    if (expected < 1) {
      break;
    }
    long actual = static_cast<long>(Bucket(proposed).size());
    if (expected - actual > 1) {
      found_valid_place = true;
      break;
    }
    proposed++;
  }

  if (found_valid_place) {
    std::vector<int32_t> &candidates = Bucket(proposed - 1);
    const size_t active_n = active_end_[proposed - 1];
    if (active_n > 0) {
      std::uniform_int_distribution<size_t> pick(0, active_n - 1);
      const size_t idx = pick(rng);
      const int32_t chosen = candidates[idx];
      // Remove from active prefix of candidates while keeping [0, active_n - 1) active.
      candidates[idx] = candidates[active_n - 1];
      candidates[active_n - 1] = candidates.back();
      candidates.pop_back();
      active_end_[proposed - 1] = active_n - 1;

      std::vector<int32_t> &dest = Bucket(proposed);
      const size_t dest_active = active_end_[proposed];
      dest.push_back(chosen);
      if (dest_active + 1 < dest.size()) {
        std::swap(dest[dest_active], dest.back());
      }
      active_end_[proposed] = dest_active + 1;
      return chosen;
    }
  }

  int32_t author = next_author_id_++;
  birth_year_.push_back(static_cast<int16_t>(current_year));
  std::vector<int32_t> &b1 = Bucket(1);
  b1.push_back(author);
  if (max_lifetime_ > 0) {
    const size_t b1_active = active_end_[1];
    if (b1_active + 1 < b1.size()) {
      std::swap(b1[b1_active], b1.back());
    }
    active_end_[1] = b1_active + 1;
  }
  return author;
}

void AuthorRegistry::ComputeReputations(std::span<const int32_t> paper_author,
                                        const BidirectionalCSR &csr) {
  const size_t num_authors = static_cast<size_t>(next_author_id_);
  const size_t num_papers = std::min(paper_author.size(), csr.NumNodes());
  reputation_.assign(num_authors, 0);
  if (num_authors == 0 || num_papers == 0) {
    return;
  }

  // Group papers by author (counting sort), then compute each h-index from
  // the in-degrees of that author's papers.
  Column<uint64_t> offsets;
  offsets.Resize(num_authors + 1, 0);
  uint64_t *off = offsets.data();
  bool out_of_range = false;
#pragma omp parallel for schedule(static) reduction(|| : out_of_range)
  for (size_t p = 0; p < num_papers; ++p) {
    int32_t a = paper_author[p];
    if (a >= 0) {
      if (static_cast<size_t>(a) >= num_authors) {
        out_of_range = true;
        continue;
      }
      __atomic_fetch_add(&off[a], 1, __ATOMIC_RELAXED);
    }
  }
  if (out_of_range) {
    throw std::runtime_error("AuthorRegistry: a paper refers to an unknown author ID");
  }
  const uint64_t total = ExclusiveScanInPlace(off, num_authors + 1);

  Column<uint32_t> degrees;
  degrees.ResizeUninitialized(total);
  {
    Column<uint64_t> cursor;
    cursor.ResizeUninitialized(num_authors);
    std::memcpy(cursor.data(), off, num_authors * sizeof(uint64_t));
    uint64_t *cur = cursor.data();
    uint32_t *deg = degrees.data();
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < num_papers; ++p) {
      int32_t a = paper_author[p];
      if (a >= 0) {
        uint64_t pos = __atomic_fetch_add(&cur[a], 1, __ATOMIC_RELAXED);
        deg[pos] = csr.InDegree(static_cast<int32_t>(p));
      }
    }
  }

#pragma omp parallel
  {
    std::vector<uint32_t> freq;
#pragma omp for schedule(dynamic, 1024)
    for (size_t a = 0; a < num_authors; ++a) {
      const uint64_t lo = off[a];
      const uint64_t hi = off[a + 1];
      const size_t n = static_cast<size_t>(hi - lo);
      if (n == 0) {
        continue;
      }
      freq.assign(n + 1, 0);
      for (uint64_t i = lo; i < hi; ++i) {
        freq[std::min<size_t>(n, degrees[i])]++;
      }
      size_t h = n;
      uint64_t at_least = freq[n];
      while (h > at_least) {
        --h;
        at_least += freq[h];
      }
      reputation_[a] = static_cast<int32_t>(h);
    }
  }
}

} // namespace ladybug
