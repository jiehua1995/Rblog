// A deliberately small de Bruijn assembler, used only to measure how graph
// structure responds to k, coverage, error rate and repeat length.
//
// Simplifications, all stated in the post:
//   * reads come from the forward strand only, so k-mers need no canonical
//     form and the graph is a plain directed graph rather than bidirected;
//   * no paired-end, no scaffolding, no polishing;
//   * the only error model is uniform substitution;
//   * k-mers are packed into 128-bit integers so that k up to 61 fits.
//
// [[Rcpp::plugins(cpp17)]]
#include <Rcpp.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <functional>

using namespace Rcpp;

typedef unsigned __int128 kmer_t;

struct hash128 {
  std::size_t operator()(kmer_t x) const {
    uint64_t hi = (uint64_t) (x >> 64), lo = (uint64_t) x;
    return (std::size_t) (lo ^ (hi * 0x9e3779b97f4a7c15ULL) ^ (hi >> 29));
  }
};

static inline kmer_t b2(char c) {
  switch (c) {
    case 'A': return 0;
    case 'C': return 1;
    case 'G': return 2;
    default:  return 3;
  }
}

static inline kmer_t mask_of(int k) {
  return (((kmer_t) 1) << (2 * k)) - 1;
}

// [[Rcpp::export]]
List sim_reads(std::string genome, int n_reads, int read_len, double err_rate) {
  const int G = (int) genome.size();
  CharacterVector out(n_reads);
  IntegerVector pos(n_reads);
  const char alphabet[4] = {'A', 'C', 'G', 'T'};
  for (int i = 0; i < n_reads; ++i) {
    int p = (int) std::floor(R::unif_rand() * (G - read_len + 1));
    std::string r = genome.substr(p, read_len);
    if (err_rate > 0) {
      for (int j = 0; j < read_len; ++j) {
        if (R::unif_rand() < err_rate) {
          char old = r[j];
          char nw = old;
          while (nw == old) nw = alphabet[(int) (R::unif_rand() * 4)];
          r[j] = nw;
        }
      }
    }
    out[i] = r;
    pos[i] = p + 1;
  }
  return List::create(_["reads"] = out, _["start"] = pos);
}

// multiplicity of every distinct k-mer, for the k-mer spectrum
// [[Rcpp::export]]
IntegerVector kmer_multiplicity(CharacterVector reads, int kk) {
  std::unordered_map<kmer_t, uint32_t, hash128> h;
  h.reserve(1u << 21);
  const kmer_t mask = mask_of(kk);
  for (R_xlen_t r = 0; r < reads.size(); ++r) {
    const std::string s(reads[r]);
    if ((int) s.size() < kk) continue;
    kmer_t x = 0;
    for (int i = 0; i < kk; ++i) x = (x << 2) | b2(s[i]);
    h[x]++;
    for (int i = kk; i < (int) s.size(); ++i) {
      x = ((x << 2) | b2(s[i])) & mask;
      h[x]++;
    }
  }
  IntegerVector out((R_xlen_t) h.size());
  R_xlen_t i = 0;
  for (const auto &kv : h) out[i++] = (int) kv.second;
  return out;
}

// build the (k+1)-mer graph, simplify nothing, and report its shape
// [[Rcpp::export]]
List assemble_stats(CharacterVector reads, int kk, int min_count) {
  const int K = kk + 1;
  const kmer_t kmask = mask_of(K);
  const kmer_t nmask = mask_of(kk);

  std::unordered_map<kmer_t, uint32_t, hash128> h;
  h.reserve(1u << 21);
  long long total = 0;
  for (R_xlen_t r = 0; r < reads.size(); ++r) {
    const std::string s(reads[r]);
    if ((int) s.size() < K) continue;
    kmer_t x = 0;
    for (int i = 0; i < K; ++i) x = (x << 2) | b2(s[i]);
    h[x]++;
    total++;
    for (int i = K; i < (int) s.size(); ++i) {
      x = ((x << 2) | b2(s[i])) & kmask;
      h[x]++;
      total++;
    }
  }

  std::unordered_map<kmer_t, std::vector<kmer_t>, hash128> adj;
  std::unordered_map<kmer_t, int, hash128> indeg, outdeg;
  adj.reserve(h.size());
  long long kept = 0;
  for (const auto &kv : h) {
    if ((int) kv.second < min_count) continue;
    const kmer_t pre = kv.first >> 2;
    const kmer_t suf = kv.first & nmask;
    adj[pre].push_back(suf);
    outdeg[pre]++;
    indeg[suf]++;
    kept++;
  }

  auto ekey = [](kmer_t u, kmer_t v) { return (u << 2) | (v & 3); };
  std::unordered_set<kmer_t, hash128> used;
  std::vector<long long> lens;

  auto walk = [&](kmer_t u, kmer_t v) {
    long long len = kk + 1;
    kmer_t a = u, b = v;
    used.insert(ekey(a, b));
    while (indeg[b] == 1 && outdeg[b] == 1) {
      kmer_t c = adj[b][0];
      if (used.count(ekey(b, c))) break;
      used.insert(ekey(b, c));
      a = b;
      b = c;
      len++;
    }
    lens.push_back(len);
  };

  // every node that is not a clean pass-through starts at least one unitig
  for (const auto &kv : adj) {
    kmer_t u = kv.first;
    if (indeg[u] == 1 && outdeg[u] == 1) continue;
    for (kmer_t v : kv.second) {
      if (!used.count(ekey(u, v))) walk(u, v);
    }
  }
  // anything left is a cycle
  for (const auto &kv : adj) {
    kmer_t u = kv.first;
    for (kmer_t v : kv.second) {
      if (!used.count(ekey(u, v))) walk(u, v);
    }
  }

  long long total_len = 0, longest = 0;
  for (long long x : lens) {
    total_len += x;
    if (x > longest) longest = x;
  }
  std::vector<long long> s(lens);
  std::sort(s.begin(), s.end(), std::greater<long long>());
  long long half = total_len / 2, acc = 0, n50 = 0;
  for (long long x : s) {
    acc += x;
    if (acc >= half) { n50 = x; break; }
  }

  return List::create(
    _["n_kmers_distinct"] = (double) h.size(),
    _["n_kmers_total"]    = (double) total,
    _["n_edges"]          = (double) kept,
    _["n_nodes"]          = (double) adj.size(),
    _["n_unitigs"]        = (double) lens.size(),
    _["n50"]              = (double) n50,
    _["longest"]          = (double) longest,
    _["total_len"]        = (double) total_len,
    _["unitig_len"]       = wrap(lens)
  );
}
