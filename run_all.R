args <- commandArgs(trailingOnly=TRUE)
profile <- if (length(args)) args[1] else "study"
stopifnot(profile %in% c("demo","study","full"))
selector <- if (length(args)>1L) args[2] else "all"
output <- if (profile=="study") "results" else file.path("results",profile)
dir.create(output,showWarnings=FALSE,recursive=TRUE)
suppressPackageStartupMessages(library(ergm))
for (file in c("data","ame","sbm","ergm","ergm_regularized","evaluation","design")) source(file.path("src",paste0(file,".R")))
source(file.path("config",paste0(profile,".R")))
rng <- RNGkind("Mersenne-Twister","Inversion","Rejection")
if (selector == "all" || grepl("^real",selector)) {
  data <- read_infinito()
  specs <- if (profile=="demo") real_models[demo_models] else real_models
  seeds <- if (selector %in% c("all","real")) config$seeds else as.integer(sub("^real-","",selector))
  stopifnot(all(seeds %in% config$seeds))
  for (seed in seeds)
    run_split(data,specs,config,seed,"infinito",file.path(output,paste0("real-",seed,".rds")),
     keep=seed==config$seeds[1])
}
if ((selector=="all" || grepl("^simulation",selector)) && config$simulation_reps>0L) {
  reduced <- config
  reduced$chains <- 2L
  reduced$ame_scan <- min(config$ame_scan,450L)
  reduced$ame_burn <- min(config$ame_burn,300L)
  reduced$sbm_scan <- min(config$sbm_scan,220L)
  reduced$sbm_burn <- min(config$sbm_burn,140L)
  specs <- real_models[c("srm","ame_r2","sbm_k3","sbm_dp","ergm_edges","ergm_penalized")]
  types <- c("additive","ame","sbm","ergm")
  cases <- if (selector %in% c("all","simulation")) seq_along(types) else match(sub("^simulation-","",selector),types)
  stopifnot(all(!is.na(cases)))
  for (t in cases) for (r in seq_len(config$simulation_reps)) {
    seed <- 83000L + t*100L+r
    data <- synthetic_data(types[t],r,seed)
    run_split(data,specs,reduced,seed,types[t],
      file.path(output,paste0("sim-",types[t],"-",r,".rds")))
  }
}
if (selector %in% c("all","report")) {
  source("src/report.R")
  report_results(output,read_infinito(),config,profile)
}

