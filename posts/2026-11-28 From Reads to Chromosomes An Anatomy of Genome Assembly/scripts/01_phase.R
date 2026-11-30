# E02: how k, repeat length and error rate change the shape of the graph.
# Run from the post directory: Rscript scripts/01_phase.R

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

cov <- 30
rl <- 100L

# ---- sweep 1: repeat length against k --------------------------------------
# The graph is resolved only when no k-mer lies entirely inside the repeat,
# i.e. when k > repeat length. Hold k fixed, move the repeat across it.
Ls <- c(10L, 15L, 21L, 26L, 31L, 41L, 61L, 100L, 300L, 1000L, 3000L, 6000L)
Ks1 <- c(21L, 31L, 61L)
grid1 <- list()
for (L in Ls) {
  g <- make_genome(L)
  G <- nchar(g$seq)
  rd <- sim_reads(g$seq, round(cov * G / rl), rl, 0)$reads
  for (k in Ks1) {
    st <- assemble_stats(rd, k, 1)
    grid1[[length(grid1) + 1]] <- data.table(
      L = L, k = k, G = G, n_unitigs = st$n_unitigs, n50 = st$n50,
      longest = st$longest, total = st$total_len, inflation = st$total_len / G,
      n_edges = st$n_edges
    )
  }
}
sw1 <- rbindlist(grid1)
save_metrics("e02_k_sweep", sw1)

# ---- sweep 2: error rate and k-mer filtering -------------------------------
g <- make_genome(3000L)
G <- nchar(g$seq)
grid2 <- list()
for (e in c(0, 0.001, 0.005, 0.01, 0.02)) {
  rd <- sim_reads(g$seq, round(cov * G / rl), rl, e)$reads
  for (mc in c(1L, 2L)) {
    st <- assemble_stats(rd, 31L, mc)
    grid2[[length(grid2) + 1]] <- data.table(
      err = e, min_count = mc, k = 31L, n_unitigs = st$n_unitigs,
      n50 = st$n50, total = st$total_len, inflation = st$total_len / G,
      n_edges = st$n_edges
    )
  }
}
sw2 <- rbindlist(grid2)
save_metrics("e02_error_sweep", sw2)

# ---- figure: the phase transition ------------------------------------------
sw1[, k_lab := factor(paste0("k = ", k), levels = paste0("k = ", Ks1))]

p1 <- ggplot(sw1, aes(L, n50 / 1000, colour = k_lab)) +
  geom_line(linewidth = .7) +
  geom_point(size = 1.6) +
  geom_vline(xintercept = Ks1, linetype = "dashed", colour = "grey70", linewidth = .3) +
  scale_x_log10(breaks = c(10, 31, 100, 300, 1000, 3000, 6000)) +
  scale_colour_manual(values = c(blog_pal[["blue"]], blog_pal[["vermillion"]],
                                 blog_pal[["green"]]), name = NULL) +
  labs(x = "重复长度 L（bp，对数）/ repeat length", y = "N50（kb）") +
  ggtitle("a. N50 的悬崖 / the N50 cliff")

p2 <- ggplot(sw1, aes(L, n_unitigs, colour = k_lab)) +
  geom_line(linewidth = .7) +
  geom_point(size = 1.6) +
  geom_vline(xintercept = Ks1, linetype = "dashed", colour = "grey70", linewidth = .3) +
  scale_x_log10(breaks = c(10, 31, 100, 300, 1000, 3000, 6000)) +
  scale_y_log10() +
  scale_colour_manual(values = c(blog_pal[["blue"]], blog_pal[["vermillion"]],
                                 blog_pal[["green"]]), name = NULL) +
  labs(x = "重复长度 L（bp，对数）/ repeat length", y = "unitig 数 / unitigs（log）") +
  ggtitle("b. 断成几段 / how many pieces")

fig02 <- p1 + p2 + plot_layout(guides = "collect") &
  theme_blog(base_size = 10) &
  theme(legend.position = "bottom", plot.title = element_text(size = 9))
save_fig(fig02, "fig02_phase", width = 9.2, height = 4.2)

# ---- figure: error rate and filtering --------------------------------------
sw2[, filt := factor(ifelse(min_count == 1, "不过滤 / no filter",
                            "过滤 count ≥ 2 / filter count ≥ 2"),
                     levels = c("不过滤 / no filter", "过滤 count ≥ 2 / filter count ≥ 2"))]

q1 <- ggplot(sw2, aes(err * 100, n_unitigs, colour = filt)) +
  geom_line(linewidth = .7) +
  geom_point(size = 1.6) +
  scale_y_log10() +
  scale_x_continuous(breaks = c(0, 0.1, 0.5, 1, 2)) +
  scale_colour_manual(values = c(blog_pal[["vermillion"]], blog_pal[["blue"]]), name = NULL) +
  labs(x = "替换错误率 / substitution error (%)",
       y = "unitig 数 / unitigs（log）") +
  ggtitle("a. 错误制造的假分支 / false branches from errors")

q2 <- ggplot(sw2, aes(err * 100, inflation, colour = filt)) +
  geom_hline(yintercept = 1, linetype = "dashed", colour = "grey60", linewidth = .3) +
  geom_line(linewidth = .7) +
  geom_point(size = 1.6) +
  scale_x_continuous(breaks = c(0, 0.1, 0.5, 1, 2)) +
  scale_colour_manual(values = c(blog_pal[["vermillion"]], blog_pal[["blue"]]), name = NULL) +
  labs(x = "替换错误率 / substitution error (%)",
       y = "输出总长 / 基因组总长") +
  ggtitle("b. 大于 1 是噪声，小于 1 是塌缩 / noise vs collapse")

fig03 <- q1 + q2 + plot_layout(guides = "collect") &
  theme_blog(base_size = 10) &
  theme(legend.position = "bottom", plot.title = element_text(size = 9))
save_fig(fig03, "fig03_error", width = 9.2, height = 4.2)

cat("01_phase done\n")
print(dcast(sw1[, .(L, k, n50 = round(n50 / 1000, 1))], L ~ k, value.var = "n50"))
print(sw2[, .(err, filt, n_unitigs, n50 = round(n50 / 1000, 1), infl = round(inflation, 2))])
