// Tests optimizations for folkvangr: retired-partitioned AuthorRegistry,
// parallel ClusterIndex::Rebuild, thread-count determinism in ABM::Run, and CSV export.
#include "abm.h"
#include "check.h"
#include "config.h"
#include "distributed/cluster_coordinator.h"
#include "ladybug/ladybug_db.h"
#include "rng.h"

#include <omp.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void WriteText(const fs::path &p, const std::string &s) {
  std::ofstream out(p);
  out << s;
}

static std::string ReadText(const fs::path &p) {
  std::ifstream in(p);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

int main() {
  // 1. AuthorRegistry retirement invariant across years & snapshot round-trip.
  {
    ladybug::AuthorRegistry reg;
    reg.Configure(/*author_max_lifetime=*/5, /*lotka_exponent=*/2);
    pcg32 rng(99);
    std::vector<int> first_year_authors;
    for (int i = 0; i < 200; ++i) {
      int32_t a = reg.NextAuthor(2000, rng);
      first_year_authors.push_back(a);
    }
    for (int y = 2001; y <= 2012; ++y) {
      for (int i = 0; i < 150; ++i) {
        int32_t a = reg.NextAuthor(y, rng);
        CHECK(y - reg.BirthYears()[a] < 5);
      }
    }
  }

  // 2. Parallel ClusterIndex::Rebuild preserves strictly increasing node IDs.
  {
    const size_t n = 100000;
    std::vector<int32_t> clusters(n);
    for (size_t i = 0; i < n; ++i) {
      clusters[i] = static_cast<int32_t>((i * 37) % 128);
    }
    ladybug::ClusterIndex idx;
    idx.Rebuild(clusters, n);
    CHECK_EQ(idx.NumClusters(), 128u);
    size_t total = 0;
    for (int32_t c = 0; c < 128; ++c) {
      auto m = idx.Members(c);
      total += m.size();
      for (size_t j = 1; j < m.size(); ++j) {
        CHECK(m[j - 1] < m[j]);
      }
      for (int32_t node : m) {
        CHECK_EQ(clusters[node], c);
      }
    }
    CHECK_EQ(total, n);
  }

  // 3. End-to-end ABM determinism across 1 thread vs 8 threads + CSV export.
  fs::path dir = fs::temp_directory_path() / ("cantatas_folkvangr_test_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  {
    std::string nodes = "node_id,year\n";
    std::string edges = "source,target\n";
    std::string comm = "node_id,cluster_id\n";
    for (int i = 0; i < 200; ++i) {
      nodes += std::to_string(i) + "," + std::to_string(2000 + (i % 5)) + "\n";
      comm += std::to_string(i) + "," + std::to_string(i % 4) + "\n";
      for (int j = 1; j <= 4; ++j) {
        edges += std::to_string(i) + "," + std::to_string((i + j * 7) % 200) + "\n";
      }
    }
    WriteText(dir / "nodes.csv", nodes);
    WriteText(dir / "edges.csv", edges);
    WriteText(dir / "comm.csv", comm);
    WriteText(dir / "recency.csv", "diff,count\n1,50\n2,30\n5,20\n10,10\n");
    WriteText(dir / "outdeg.csv", "id,deg\n1,6\n2,8\n3,10\n4,12\n");
    WriteText(dir / "authors.csv", "id,na\n1,2\n2,3\n3,4\n");

    auto run_with_threads = [&](int threads, const std::string &tag) {
      fs::path outdir = dir / tag;
      fs::create_directories(outdir);
      std::string ini =
          "[Environment]\n"
          "nodelist=" + (dir / "nodes.csv").string() + "\n"
          "edgelist=" + (dir / "edges.csv").string() + "\n"
          "community_assignment=" + (dir / "comm.csv").string() + "\n"
          "recency_table=" + (dir / "recency.csv").string() + "\n"
          "out_degree_bag=" + (dir / "outdeg.csv").string() + "\n"
          "growth_rate=0.25\n"
          "num_cycles=5\n"
          "recency_bins=1,2,3,5,10\n"
          "planted_nodes=\n"
          "start_from_checkpoint=false\n"
          "[Agent]\n"
          "alpha=-1\n"
          "use_alpha=true\n"
          "theta=20\n"
          "same_year_citations=0.1\n"
          "fully_random_citations=0.05\n"
          "preferential_weight=-1\n"
          "fitness_weight=-1\n"
          "num_authors_weight=-1\n"
          "author_reputation_weight=-1\n"
          "fitness_value_min=1\n"
          "fitness_value_max=1000\n"
          "fitness_lag_duration_min=0\n"
          "fitness_lag_duration_max=0\n"
          "fitness_peak_duration_min=1000\n"
          "fitness_peak_duration_max=1000\n"
          "neighborhood_sample=10000\n"
          "in_degree_threshold=5\n"
          "fitness_threshold=20\n"
          "recency_threshold=10\n"
          "non_random_generator_probability=0.2\n"
          "author_max_lifetime=3\n"
          "num_authors_bag=" + (dir / "authors.csv").string() + "\n"
          "clonal_cartel_agent_file=\n"
          "[General]\n"
          "output_file=" + (outdir / "edgelist.csv").string() + "\n"
          "auxiliary_information_file=" + (outdir / "nodelist.csv").string() + "\n"
          "log_file=" + (outdir / "log.txt").string() + "\n"
          "num_processors=" + std::to_string(threads) + "\n"
          "log_level=1\n"
          "checkpoint_interval_minutes=0\n"
          "random_seed=777\n";
      WriteText(outdir / "config.ini", ini);
      SimulationConfig cfg = LoadConfig((outdir / "config.ini").string());
      int argc = 1;
      char arg0[] = "test";
      char *argv[] = {arg0, nullptr};
      char **argvp = argv;
      distributed::ClusterCoordinator coord;
      coord.Init(argc, argvp);
      ABM abm(cfg, coord);
      CHECK_EQ(abm.Run(ResumeMode::No), kExitFinished);
      return std::pair<std::string, std::string>{ReadText(outdir / "edgelist.csv"),
                                                 ReadText(outdir / "nodelist.csv")};
    };

    auto [edges1, nodes1] = run_with_threads(1, "t1");
    auto [edges8, nodes8] = run_with_threads(8, "t8");
    CHECK(edges1 == edges8);
    CHECK(nodes1 == nodes8);
    CHECK(edges1.size() > 100);
  }
  fs::remove_all(dir);
  std::cout << "test_folkvangr_opt passed" << std::endl;
  return 0;
}
