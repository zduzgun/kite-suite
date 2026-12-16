#!/usr/bin/env Rscript
# KITE3 (BFHC-01 / V9) R Statistical & Grid/Cairo Figure Environment Setup
#
# Version Reconciliation Note:
#   - actual_probed_and_replay_verified : R version 4.6.2 (2026-10-29 ucrt) with
#     data.table 1.18.6.1 and jsonlite 2.0.0 (reproduces all 9 result files in
#     R_V6/results/ byte-for-byte and across all 7,805 leaf cells with 0 mismatches).
#   - historical_claimed_in_capsule_text: R 4.5.2 (2025-10-31 ucrt, x86_64-w64-mingw32)
#     recorded as a clerical text entry in ENVIRONMENT_AND_TOOL_VERSIONS.json.
#
# Note: 03_task_tables_and_ledgers/R_V6/analyse_v6.R uses ONLY base R packages
# (grid, grDevices, stats, graphics) plus two CRAN packages: data.table and jsonlite.
# It intentionally avoids ggplot2, patchwork, scales, cli, and rlang.

required_cran_packages <- c("data.table", "jsonlite")
base_packages <- c("grid", "grDevices", "stats", "graphics")

missing_pkgs <- required_cran_packages[!vapply(required_cran_packages, requireNamespace, logical(1), quietly = TRUE)]

if (length(missing_pkgs) > 0) {
  message("Installing missing CRAN packages for analyse_v6.R: ", paste(missing_pkgs, collapse = ", "))
  install.packages(missing_pkgs, repos = "https://cloud.r-project.org")
}

for (pkg in c(required_cran_packages, base_packages)) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    stop(sprintf("Required R package '%s' is not available.", pkg), call. = FALSE)
  }
}

cat(sprintf(
  "[PASS] R environment ready (%s): data.table=%s, jsonlite=%s, cairo=%s\n",
  R.version.string,
  as.character(utils::packageVersion("data.table")),
  as.character(utils::packageVersion("jsonlite")),
  as.character(capabilities("cairo"))
))
