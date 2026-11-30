# E03: how much coverage you need, and how long a read must be to span a repeat.
# Run from the post directory: Rscript scripts/02_coverage.R

suppressPackageStartupMessages({
  library(Rcpp)
  library(data.table)
  library(ggplot2)
  library(patchwork)
  library(jsonlite)
})
source("R/io.R")
source("../../theme-blog.R")
dir.create("../../.rcpp-cache", showWarnings = FALSE, recursive = TRUE)
sourceCpp("R/assemble.cpp", cacheDir = "../../.rcpp-cache")

set.seed(20261128)

rl <- 100L

# ---- sweep 3: coverage ------------------------------------------------------
# A repeat of 20 bp is shorter than k = 31, so the graph can resolve it and the
# only remaining question is whether every k-mer is seen at all.
g <- make_genome(20L)
G <- nchar(g$seq)
covs <- c(1, 2, 3, 5, 8, 12, 20, 30, 50)
grid3 <- list()
for (cv in covs) {
  rd <- sim_reads(g$seq, round(cv * G / rl), rl, 0)$reads
  st <- assemble_stats(rd, 31L, 1)
  grid3[[length(grid3) + 1]] <- data.table(
    cov = cv, G = G, n_unitigs = st$n_unitigs, n50 = st$n50,
    inflation = st$total_len / G,
    seen = st$n_kmers_distinct / (G - 31),
    n_edges = st$n_edges
  )
}
sw3 <- rbindlist(grid3)
save_metrics("e03_coverage", sw3)

# ---- sweep 4: read length against a 3000 bp repeat -------------------------
# A read can only link the two flanks of a copy if it covers the whole copy.
g2 <- make_genome(3000L)
G2 <- nchar(g2$seq)
L <- g2$L
a <- g2$copies[1]            # first base of copy 1
b <- a + L - 1L              # last base of copy 1
rlens <- c(100, 250, 500, 1000, 2000, 3000, 5000, 10000, 20000)
cov <- 30
grid4 <- list()
for (R in rlens) {
  n <- round(cov * G2 / R)
  s <- sim_reads(g2$seq, n, R, 0)$start
  spans <- sum(s <= a - 1 & s + R - 1 >= b + 1)
  # a read spans the copy if its start lies in [a-(R-L-1), a-1], intersected
  # with the window of legal starts [1, G-R+1]
  lo <- max(1, a - (R - L - 1))
  hi <- min(a - 1, G2 - R + 1)
  exp_spans <- n * max(0, hi - lo + 1) / (G2 - R + 1)
  grid4[[length(grid4) + 1]] <- data.table(
    read_len = R, n_reads = n, spans = spans, expected = exp_spans,
    frac = spans / n
  )
}
sw4 <- rbindlist(grid4)
save_metrics("e04_read_len", list(table = sw4, repeat_len = L, genome = G2,
                                   copies = g2$copies))

# ---- figure: coverage -------------------------------------------------------
c1 <- ggplot(sw3, aes(cov, n50 / 1000)) +
  geom_line(colour = blog_pal[["blue"]], linewidth = .7) +
  geom_point(colour = blog_pal[["blue"]], size = 1.8) +
  geom_hline(yintercept = G / 1000, linetype = "dashed", colour = "grey60", linewidth = .3) +
  scale_x_continuous(breaks = c(1, 2, 3, 5, 8, 12, 20, 30, 50)) +
  labs(x = "覆盖度 / coverage（×）", y = "N50（kb）") +
  ggtitle("a. 覆盖度不够就断 / gaps at low coverage")

c2 <- ggplot(sw3, aes(cov, inflation)) +
  geom_hline(yintercept = 1, linetype = "dashed", colour = "grey60", linewidth = .3) +
  geom_line(colour = blog_pal[["vermillion"]], linewidth = .7) +
  geom_point(colour = blog_pal[["vermillion"]], size = 1.8) +
  scale_x_continuous(breaks = c(1, 2, 3, 5, 8, 12, 20, 30, 50)) +
  labs(x = "覆盖度 / coverage（×）", y = "输出总长 / 基因组总长") +
  ggtitle("b. 拼回的比例 / fraction recovered")

fig04 <- c1 + c2 + plot_layout(ncol = 2) &
  theme_blog(base_size = 10) &
  theme(plot.title = element_text(size = 9))
save_fig(fig04, "fig04_coverage", width = 9.2, height = 3.8)

# ---- figure: read length ----------------------------------------------------
fig05 <- ggplot(sw4, aes(read_len, spans)) +
  geom_vline(xintercept = L, linetype = "dashed", colour = blog_pal[["vermillion"]],
             linewidth = .4) +
  geom_line(colour = blog_pal[["blue"]], linewidth = .7) +
  geom_point(colour = blog_pal[["blue"]], size = 2) +
  annotate("text", x = L * 1.15, y = max(sw4$spans) * 0.85,
           label = "读长 = 重复长度 / read length = repeat length",
           hjust = 0, size = 2.8, colour = blog_pal[["vermillion"]]) +
  scale_x_log10(breaks = c(100, 250, 500, 1000, 3000, 10000, 20000)) +
  labs(x = "读长 / read length（bp，对数）",
       y = "跨越重复的读段数 / reads") +
  ggtitle("3000 bp 的重复上，多长的读段能跨过去 / how long a read must be") +
  theme_blog(base_size = 10) +
  theme(plot.title = element_text(size = 9.5))

save_fig(fig05, "fig05_readlen", width = 7.8, height = 4.0)

cat("02_coverage done\n")
print(sw3)
print(sw4)
