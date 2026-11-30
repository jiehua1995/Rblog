# E05: the catalogue of assemblers as a data set.
# Run from the post directory: Rscript scripts/03_catalog.R

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(jsonlite)
})
source("R/io.R")
source("../../theme-blog.R")

tl <- fread("catalog.csv")

algo_lab <- c(greedy = "贪心 / greedy", olc = "OLC", euler = "欧拉路径 / Eulerian",
              dbg = "de Bruijn", string = "string graph", repeatgraph = "重复图 / repeat graph",
              fuzzy = "模糊 dBG / fuzzy dBG", marker = "标记索引 / marker",
              hybrid = "混合 / hybrid")
in_lab <- c(sanger = "Sanger", short = "短读段 / short", long = "长读段 / long",
            hifi = "HiFi", hybrid = "短 + 长 / hybrid")

tl[, algo := factor(algo, levels = names(algo_lab))]
tl[, input := factor(input, levels = names(in_lab))]
tl[, era := cut(year, breaks = c(1994, 2007, 2012, 2017, 2022),
                labels = c("1995–2007", "2008–2012", "2013–2017", "2018–2022"))]

algo_cols <- c(greedy = blog_pal[["grey"]], olc = blog_pal[["blue"]],
               euler = blog_pal[["sky"]], dbg = blog_pal[["vermillion"]],
               string = blog_pal[["green"]], repeatgraph = blog_pal[["purple"]],
               fuzzy = blog_pal[["orange"]], marker = "#7F5A83",
               hybrid = "#8C6D31")

save_metrics("e05_catalog", list(
  n_tool = nrow(tl),
  n_lang = as.list(table(tl$lang)),
  n_algo = as.list(table(tl$algo)),
  first = min(tl$year),
  last = max(tl$year),
  n_short = sum(tl$input %in% c("short")),
  n_long = sum(tl$input %in% c("long", "hifi")),
  n_hybrid = sum(tl$input == "hybrid"),
  n_c = sum(tl$lang == "C"),
  n_cpp = sum(tl$lang == "C++"),
  n_py = sum(tl$lang == "Python")
))

# ---- figure: timeline -------------------------------------------------------
fig06 <- ggplot(tl, aes(year, input, colour = algo)) +
  geom_jitter(width = 0, height = 0.16, size = 2.2, alpha = .95) +
  geom_text(data = tl[tool %in% c("Phrap", "Velvet", "MEGAHIT", "Flye", "hifiasm")],
            aes(label = tool), nudge_y = 0.3, size = 2.5, colour = "grey25",
            show.legend = FALSE) +
  scale_colour_manual(values = algo_cols, name = NULL) +
  scale_y_discrete(labels = in_lab) +
  scale_x_continuous(breaks = seq(1995, 2022, 5)) +
  labs(x = "发布年份 / year", y = NULL) +
  guides(colour = guide_legend(ncol = 1)) +
  theme_blog(base_size = 10) +
  theme(legend.position = "right")

save_fig(fig06, "fig06_timeline", width = 9.4, height = 3.9)

# ---- figure: algorithm against input ----------------------------------------
hm <- tl[, .N, by = .(algo, input)]
fig07 <- ggplot(hm, aes(input, algo, fill = N)) +
  geom_tile(colour = "white", linewidth = .9) +
  geom_text(aes(label = N), size = 3.2) +
  scale_fill_gradient(low = "grey95", high = blog_pal[["blue"]], guide = "none") +
  scale_x_discrete(labels = in_lab) +
  scale_y_discrete(labels = algo_lab) +
  labs(x = "输入 / input", y = NULL,
       title = "算法族与输入类型：每一格都是一个时代的产物 / each cell is a product of its era") +
  theme_blog(base_size = 10)

save_fig(fig07, "fig07_algo_input", width = 7.6, height = 4.2)

cat("03_catalog done:", nrow(tl), "tools\n")
print(table(tl$algo))
print(table(tl$input))
