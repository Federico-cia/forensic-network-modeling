ame <- function(rank=0L, additive=TRUE, cov=FALSE, prior=NULL)
  list(family="AME",rank=rank,additive=additive,cov=cov,prior=prior)
sbm <- function(k=5L, cov=FALSE, degree=FALSE, method="bayes", a=1,b=1,alpha=1)
  list(family="SBM",method=method,dp=method=="dp",k=k,cov=cov,degree=degree,a=a,b=b,alpha=alpha)
ergm_spec <- function(cov=FALSE, degree=FALSE, closure=FALSE, regularized=FALSE)
  list(family="ERGM",cov=cov,degree=degree,closure=closure,regularized=regularized)

real_models <- list(
  probit=ame(additive=FALSE), probit_role=ame(additive=FALSE,cov=TRUE),
  srm=ame(), srrm=ame(cov=TRUE), multiplicative_r2=ame(2L,FALSE),
  ame_r1=ame(1L), ame_r2=ame(2L), ame_r3=ame(3L), ame_r5=ame(5L),
  ame_role_r1=ame(1L,TRUE,TRUE), ame_role_r2=ame(2L,TRUE,TRUE),
  ame_role_r3=ame(3L,TRUE,TRUE), ame_role_r5=ame(5L,TRUE,TRUE),
  ame_role_r2_tight=ame(2L,TRUE,TRUE,list(g=30)),
  sbm_classical=sbm(method="classical"), sbm_k3=sbm(3L), sbm_k5=sbm(5L), sbm_k7=sbm(7L),
  sbm_dp=sbm(method="dp"), sbm_dp_alt=sbm(method="dp",a=.5,b=.5,alpha=3),
  sbm_degree=sbm(method="classical",degree=TRUE),
  sbm_role=sbm(method="classical",cov=TRUE),
  sbm_degree_role=sbm(method="classical",cov=TRUE,degree=TRUE),
  ergm_edges=ergm_spec(), ergm_degree=ergm_spec(degree=TRUE),
  ergm_gwesp=ergm_spec(degree=TRUE,closure=TRUE), ergm_role=ergm_spec(cov=TRUE),
  ergm_role_gwesp=ergm_spec(cov=TRUE,degree=TRUE,closure=TRUE),
  ergm_penalized=ergm_spec(degree=TRUE,closure=TRUE,regularized=TRUE),
  ergm_role_penalized=ergm_spec(cov=TRUE,degree=TRUE,closure=TRUE,regularized=TRUE)
)

demo_models <- c("probit","srm","ame_r2","ame_role_r2","sbm_k5","sbm_dp",
                 "sbm_degree_role","ergm_edges","ergm_role","ergm_penalized","ergm_role_penalized")

fit_model <- function(input,spec,config,seed,keep) {
  switch(spec$family,
    AME=fit_ame(input,spec,config,seed,keep),
    SBM=if (spec$method %in% c("bayes","dp")) fit_bayes_sbm(input,spec,config,seed) else
      fit_classical_sbm(input,spec,seed),
    ERGM=if (isTRUE(spec$regularized)) fit_ergm_regularized(input,spec,config,seed,keep) else
      fit_ergm(input,spec,config,seed,keep))
}

run_split <- function(data, specs, config, seed, scenario, output, keep=FALSE) {
  message("Running ",scenario," seed ",seed)
  started <- Sys.time()
  fold <- make_split(nrow(data$y),seed)
  input <- make_input(data,fold)
  truth <- data$y[input$pairs]
  valid <- fold=="validation"
  test <- fold=="test"
  fits <- list()
  rows <- list()
  chain <- list()
  coefficients <- list()
  fit_reports <- list()
  memberships <- list()
  invariants <- list()
  for (i in seq_along(specs)) {
    model <- names(specs)[i]
    spec <- specs[[i]]
    timer <- Sys.time()
    message("  ",model)
    problems <- character()
    fit <- tryCatch(withCallingHandlers(fit_model(input,spec,config,seed+1000L*match(model,names(real_models)),keep),
      warning=function(w) {
        problems <<- c(problems,conditionMessage(w))
        invokeRestart("muffleWarning")
      }), error=function(e) e)
    elapsed <- as.numeric(difftime(Sys.time(),timer,units="secs"))
    fit_reports[[model]] <- if (inherits(fit,"error")) list(error=conditionMessage(fit),
      warnings=problems) else c(list(warnings_external=problems,
      optimization_code=fit$optimization_code),fit$ergm_diagnostics)
    if (inherits(fit,"error")) {
      message("    ",conditionMessage(fit))
      rows[[model]] <- data.frame(model=model,family=spec$family,cov=spec$cov,seconds=elapsed,
        status="error")
      next
    }
    fit$threshold <- choose_threshold(truth[valid],fit$prob[valid])
    scores <- predictive_scores(truth[valid],fit$prob[valid],fit$threshold)
    summary <- chain_report(fit$chains)
    rows[[model]] <- cbind(data.frame(model=model,family=spec$family,cov=spec$cov,seconds=elapsed,
      status=if (!is.null(fit$ergm_diagnostics) && isTRUE(fit$ergm_diagnostics$failure)) "ergm_failure" else "ok"),
      as.list(scores), max_rhat=if (!is.null(summary) && any(is.finite(summary$rhat)))
        max(summary$rhat,na.rm=TRUE) else NA_real_)
    if (!is.null(summary)) chain[[model]] <- cbind(model=model,summary)
    if (!is.null(fit$estimates)) coefficients[[model]] <- cbind(model=model,fit$estimates)
    if (!is.null(fit$coefficient)) coefficients[[model]] <- data.frame(model=model,
      term=names(fit$coefficient),estimate=unname(fit$coefficient),uncertainty=NA,lower=NA,upper=NA)
    if (!is.null(fit$membership) && !is.null(data$locale)) {
      uncertainty <- if (!is.null(fit$labels)) vapply(fit$labels,adjusted_rand,numeric(1),b=data$locale) else NA_real_
      memberships[[model]] <- data.frame(model=model, blocks=length(unique(fit$membership)),
        ari=adjusted_rand(fit$membership,data$locale), ari_draw_mean=mean(uncertainty),
        ari_draw_q025=unname(quantile(uncertainty,.025,na.rm=TRUE)),
        ari_draw_q975=unname(quantile(uncertainty,.975,na.rm=TRUE)),
        mean_assignment_ambiguity=if (!is.null(fit[["co"]]))
          mean(4*fit$co[upper.tri(fit$co)]*(1-fit$co[upper.tri(fit$co)])) else NA_real_)
    }
    if (keep && spec$family=="AME") {
      invariant <- data.frame(model=model,
        additive_sd=if (!is.null(fit$additive)) sd(colMeans(fit$additive)) else NA,
        interaction_sd=if (!is.null(fit$interaction_mean)) sd(fit$interaction_mean) else NA)
      if (!is.null(fit$additive)) {
        breaks <- c(.025,.5,.975)
        intervals <- t(apply(fit$additive,2,quantile,probs=breaks))
        invariant$additive_intervals_excluding_zero <- sum(intervals[,1]*intervals[,3]>0)
      }
      invariants[[model]] <- invariant
    }
    if (keep && !is.null(fit$chains)) fit_reports[[model]]$traces <- fit$chains
    fits[[model]] <- fit
  }
  validation <- bind(rows)
  eligible <- validation[validation$status=="ok",]
  eligible <- eligible[!grepl("_alt$|_tight$",eligible$model),]
  if (scenario=="infinito") eligible <- eligible[eligible$model!="probit" & eligible$model!="probit_role",]
  group <- split(eligible, paste(eligible$family,eligible$cov))
  winners <- vapply(group,function(d) d$model[which.min(d$log_loss)],character(1))
  focal <- if (scenario=="infinito") unique(c(winners,intersect(c("probit","srm","ame_r2","ame_role_r2",
    "ame_role_r2_tight","sbm_dp","sbm_dp_alt","ergm_edges","ergm_gwesp"), names(fits)))) else winners
  test_rows <- list()
  calibration <- list()
  predictive_checks <- list()
  internal <- list()
  for (i in seq_along(focal)) {
    model <- focal[i]
    fit <- fits[[model]]
    test_rows[[model]] <- cbind(data.frame(model=model,family=specs[[model]]$family,
      cov=specs[[model]]$cov,selected=model %in% winners),
      as.list(predictive_scores(truth[test],fit$prob[test],fit$threshold)))
    if (keep && (model %in% winners || model %in% c("probit","srm"))) {
      replicate_seed <- if (specs[[model]]$family=="AME") {
        if (model %in% winners) as.integer(specs[[model]]$cov)+1L else
          if (model=="probit") 7L else 8L
      } else match(model,names(real_models))
      replications <- sample_replicates(fit, input$m, config$gof_draws,seed+30000L+replicate_seed)
      predictive_checks[[model]] <- cbind(model=model, as.data.frame(t(apply(replications,1,
        function(x) network_stats(graph_matrix(x,input$pairs,input$n),data$locale)))))
    }
    cuts <- cut(fit$prob[test],breaks=c(-Inf,.05,.1,.2,.35,.5,.75,Inf))
    calibration[[model]] <- bind(lapply(split(which(test),cuts),function(idx) {
      if (!length(idx)) return(NULL)
      data.frame(model=model,bin=as.character(cuts[match(idx[1],which(test))]),
                 predicted=mean(fit$prob[idx]),observed=mean(truth[idx]),n=length(idx))
    }))
    if (keep) internal[[model]] <- fit[c("membership","co","additive","interaction_mean")]
  }
  auxiliary <- lapply(names(fits),function(model) {
    fit <- fits[[model]]
    if (is.null(fit$membership)) return(NULL)
    cbind(model=model,block_summary(fit$prob,input$pairs,fit$membership))
  })
  record <- list(scenario=scenario,seed=seed,validation=validation,test=bind(test_rows),
      calibration=bind(calibration),gof=bind(predictive_checks),
      mcmc=bind(chain),ergm=bind(coefficients),fit_reports=fit_reports,
      memberships=bind(memberships),invariants=bind(invariants),
      block=bind(auxiliary),internal=internal, time=as.numeric(difftime(Sys.time(),started,units="secs")),
      observed=network_stats(data$y,data$locale))
  saveRDS(record,output)
  invisible(record)
}

bind <- function(items) {
  items <- Filter(function(x) !is.null(x) && nrow(x)>0L,items)
  if (!length(items)) return(data.frame())
  cols <- Reduce(union,lapply(items,names))
  do.call(rbind,lapply(items,function(x) {
    for (col in setdiff(cols,names(x))) x[[col]] <- NA
    x[,cols,drop=FALSE]
  }))
}

synthetic_data <- function(type,replicate,seed) {
  set.seed(seed)
  n <- c(42L,60L,54L)[replicate]
  pairs <- dyads(n)
  strength <- c(.8,1.15,.95)[replicate]
  z <- sample(rep(seq_len(3L),length.out=n))
  a <- rnorm(n,0,.7*strength)
  u <- matrix(rnorm(n*2L,0,.7*strength),n,2L)
  eta0 <- c(-1.6,-2,-1.8)[replicate]
  p <- switch(type, additive=pnorm(eta0+outer(a,a,"+")[pairs]),
         ame=pnorm(eta0+outer(a,a,"+")[pairs]+(u%*%diag(c(1,-.65))%*%t(u))[pairs]),
         sbm=ifelse(z[pairs[,1]]==z[pairs[,2]], .32*strength,.045/strength))
  values <- if (type=="ergm") {
    spec <- ergm_spec(degree=TRUE,closure=TRUE)
    start <- ergm_network(matrix(0,n,n),rep(0,n))
    simulate_edges(start,spec,c(c(-2.2,-2.8,-2.5)[replicate],-.6,.45*strength),
      1,seed+21L,2000,choose(n,2)*85)[1,]
  } else rbinom(nrow(pairs),1,p)
  list(y=graph_matrix(values,pairs,n),lead=rep(0,n),locale=if(type=="sbm")z else NULL)
}

