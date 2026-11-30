# Small helpers for paths, figures, the shared metrics file and timing.

ensure_dir <- function(path) {
  if (!dir.exists(path)) dir.create(path, recursive = TRUE)
  invisible(path)
}

save_fig <- function(plot, name, width = 8, height = 4.4) {
  ensure_dir("figures")
  ggplot2::ggsave(file.path("figures", paste0(name, ".png")), plot,
                  width = width, height = height, dpi = 220,
                  bg = "transparent")
  invisible(plot)
}

bench_min <- function(expr, times = 5) {
  e <- substitute(expr)
  t <- microbenchmark::microbenchmark(list = list(e), times = times)
  min(as.numeric(t$time)) / 1e9
}

save_metrics <- function(key, values, file = "metrics.json") {
  ensure_dir("outputs")
  path <- file.path("outputs", file)
  all <- if (file.exists(path)) {
    jsonlite::fromJSON(path, simplifyVector = FALSE)
  } else {
    list()
  }
  clean <- function(x) {
    if (is.data.frame(x)) {
      x[] <- lapply(x, clean)
      return(x)
    }
    if (is.list(x)) return(lapply(x, clean))
    if (is.numeric(x)) {
      x[!is.finite(x)] <- NA
      return(x)
    }
    x
  }
  all[[key]] <- clean(values)
  jsonlite::write_json(all, path, auto_unbox = TRUE, pretty = TRUE,
                       digits = 10, na = "null")
  invisible(path)
}

# an exact repeat of length L, twice, between unique flanks
make_genome <- function(L, left = 10000, mid = 5000, right = 10000) {
  rnd <- function(n) paste0(sample(c("A", "C", "G", "T"), n, TRUE), collapse = "")
  unit <- rnd(L)
  g <- paste0(rnd(left), unit, rnd(mid), unit, rnd(right))
  list(seq = g,
       L = L,
       copies = c(left + 1L, left + L + mid + 1L),
       left = left, mid = mid, right = right)
}
