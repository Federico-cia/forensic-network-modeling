# Same training mask, longer chains and two additional seeds. This sensitivity
# check does not change validation selection or the primary comparison.
args <- commandArgs(TRUE)
specifications <- c("ame_r5","ame_role_r2")
if (length(args)) {
  stopifnot(length(args)==1L,args[1] %in% specifications)
  specifications <- args
}
for (file in c("data","ame","evaluation","design")) source(file.path("src",paste0(file,".R")))
source("config/study.R")
RNGkind("Mersenne-Twister","Inversion","Rejection")
config$chains <- 4L
config$ame_burn <- 620L
config$ame_scan <- 880L
seed <- config$seeds[1L]
data <- read_infinito()
fold <- make_split(nrow(data$y),seed)
input <- make_input(data,fold)
truth <- data$y[input$pairs]
directory <- "results/diagnostics"
dir.create(directory,showWarnings=FALSE,recursive=TRUE)
for (model in specifications) {
  started <- Sys.time()
  extra <- fit_ame(input,real_models[[model]],config,seed+1000L*match(model,names(real_models)),TRUE)
  p <- extra$prob
  threshold <- choose_threshold(truth[fold=="validation"],p[fold=="validation"])
  score <- predictive_scores(truth[fold=="test"],p[fold=="test"],threshold)
  save <- function(data,suffix)
    write.csv(data,file.path(directory,paste0("longer-chains-",model,"-",suffix,".csv")),row.names=FALSE)
  save(data.frame(model=model,seed=seed,chains=config$chains,warmup=config$ame_burn,
    retained_per_chain=nrow(extra$chains[[1]]),
    seconds=as.numeric(difftime(Sys.time(),started,units="secs")),as.list(score)),"metrics")
  save(cbind(model=model,chain_report(extra$chains)),"diagnostics")
}

