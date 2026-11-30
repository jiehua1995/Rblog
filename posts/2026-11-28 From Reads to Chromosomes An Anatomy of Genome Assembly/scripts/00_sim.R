# Build the toy genome, simulate reads, and measure the k-mer spectrum.
# Run from the post directory: Rscript scripts/00_sim.R

suppressPackageStartupMessages({
  library(Rcpp)
  library(data.table)
  library(ggplot2)
  library(jsonlite)
})
source("R/io.R")
source("../../theme-blog.R")
dir.create("../../.rcpp-cache", showWarnings = FALSE, recursive = TRUE)
sourceCpp("R/assemble.cpp", cacheDir = "../../.rcpp-cache")

ensure_dir("data")
ensure_dir("outputs")
ensure_dir("figures")

set.seed(20261128)

L <- 3000L
g <- make_genome(L)
writeLines(paste0(">toy_repeat_", L), "data/genome.fa")
cat(g$seq, file = "data/genome.fa", append = TRUE, sep = "\n")

G <- nchar(g$seq)
cov <- 30
rl <- 100L
n_reads <- round(cov * G / rl)

reads <- sim_reads(g$seq, n_reads, rl, 0)
reads_e <- sim_reads(g$seq, n_reads, rl, 0.01)
stopifnot(length(reads$reads) == n_reads)

# ---- k-mer spectrum ---------------------------------------------------------
K <- 31L
spec <- function(rd) {
  m <- kmer_multiplicity(rd, K)
  m <- m[m <= 80]
  tb <- tabulate(m, nbins = 80)
  data.frame(mult = seq_along(tb), n_kmer = tb)
}
s0 <- spec(reads$reads)
s1 <- spec(reads_e$reads)

# genome size from the spectrum: total k-mer instances / mean multiplicity of
# the main peak. A k-mer of length K sits in a read of length R in R-K+1 of the
# R possible alignments, so the peak sits at coverage * (R-K+1)/R, not at the
# coverage itself.
mode_of <- function(s) s$mult[which.max(s$n_kmer)]
peak0 <- mode_of(s0)
win <- s0[s0$mult >= peak0 - 10 & s0$mult <= peak0 + 10, ]
peak_mean <- weighted.mean(win$mult, win$n_kmer)
est_G <- sum(s0$mult * s0$n_kmer) / peak_mean

save_metrics("e01", list(
  genome_len = G,
  repeat_len = L,
  n_reads = n_reads,
  read_len = rl,
  coverage = cov,
  k = K,
  copies = g$copies,
  flanks = c(left = g$left, mid = g$mid, right = g$right),
  peak_mult = peak0,
  peak_mean = peak_mean,
  expected_peak = cov * (rl - K + 1) / rl,
  genome_from_spectrum = est_G,
  spectrum_clean = s0,
  spectrum_err = s1,
  err_kmer_frac = sum(s1$n_kmer[s1$mult <= 2]) / sum(s1$n_kmer),
  distinct_k = nrow(s0)
))

# ---- figure: the k-mer spectrum --------------------------------------------
sp <- rbind(
  data.frame(mult = s0$mult, n_kmer = s0$n_kmer, what = "错误率 0 / error-free"),
  data.frame(mult = s1$mult, n_kmer = s1$n_kmer, what = "错误率 1% / 1% substitution errors")
)
sp$what <- factor(sp$what, levels = c("错误率 0 / error-free",
                                      "错误率 1% / 1% substitution errors"))

fig01 <- ggplot(sp[sp$mult <= 60, ], aes(mult, n_kmer, fill = what)) +
  geom_col(width = .9) +
  facet_wrap(~ what, nrow = 1, scales = "free_y") +
  scale_fill_manual(values = c(blog_pal[["blue"]], blog_pal[["vermillion"]]),
                    guide = "none") +
  labs(x = "k-mer 出现次数 / k-mer multiplicity，k = 31",
       y = "不同 k-mer 的个数 / distinct k-mers",
       title = "k-mer 谱：主峰是基因组，左肩是错误 / the peak is the genome, the left shoulder is error")
save_fig(fig01, "fig01_spectrum", width = 9, height = 3.8)

cat("00_sim done: G =", G, "reads =", n_reads, "peak =", peak0,
    "est G =", round(est_G), "\n")
