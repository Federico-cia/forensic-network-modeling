ergm_network <- function(a, lead) {
  nw <- network::network(a, directed = FALSE, matrix.type = "adjacency", loops=FALSE)
  network::set.vertex.attribute(nw, "leadership", lead)
}

ergm_formula <- function(nw, spec) {
  # Bind term initializers as expected by statnet in script runs.
  terms <- c("edges", if (spec$degree) "gwdegree(0.5, fixed=TRUE)",
             if (spec$closure) "gwesp(0.5, fixed=TRUE)",
             if (spec$cov) 'nodecov("leadership")')
  reformulate(terms, response = "nw", env = environment())
}

simulate_edges <- function(nw, spec, theta, draws, seed, interval, burn, free = NULL) {
  constraint <- if (is.null(free)) ~. else ~fixallbut(free)
  sims <- stats::simulate(ergm_formula(nw,spec), coef=theta, nsim=draws, seed=seed,
             constraints=constraint, output="network", simplify=FALSE, sequential=TRUE,
             control=ergm::control.simulate.formula(MCMC.prop=~sparse,MCMC.burnin=burn, MCMC.interval=interval))
  if (inherits(sims,"network.list.list")) sims <- sims[[1L]]
  if (inherits(sims,"network")) sims <- list(sims)
  pairs <- dyads(network::network.size(nw))
  t(vapply(sims, function(g) network::as.matrix.network(g,matrix.type="adjacency")[pairs], numeric(nrow(pairs))))
}

fit_ergm <- function(input, spec, config, seed, keep) {
  nw <- ergm_network(input$mat, input$lead)
  dependent <- spec$degree || spec$closure
  initial <- if (dependent) c(qlogis(mean(input$y,na.rm=TRUE)), rep(0,as.integer(spec$degree)+as.integer(spec$closure)+as.integer(spec$cov))) else NULL
  ctrl <- ergm::control.ergm(init=initial,
    MCMLE.burnin=config$ergm_mcmc_burn, MCMLE.interval=config$ergm_mcmc_interval,
    MCMLE.samplesize=config$ergm_sample, obs.MCMLE.samplesize=config$ergm_sample,
    obs.MCMLE.burnin=config$ergm_mcmc_burn, obs.MCMLE.interval=config$ergm_mcmc_interval,
    MCMLE.maxit=config$ergm_iterations, MCMLE.termination="Hummel", MCMLE.effectiveSize=NULL,
    seed=seed, drop=FALSE)
  warnings <- character()
  fit <- withCallingHandlers(
    ergm::ergm(ergm_formula(nw,spec), control=ctrl, eval.loglik=FALSE, verbose=FALSE),
    warning=function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  theta <- coef(fit)
  stopifnot(all(is.finite(theta)))
  se <- sqrt(diag(vcov(fit)))
  estimates <- data.frame(term=names(theta), estimate=as.numeric(theta),
                          uncertainty=as.numeric(se), lower=as.numeric(theta-1.96*se),
                          upper=as.numeric(theta+1.96*se))
  diagnostics <- list(warnings=warnings, failure=isTRUE(fit$failure),
                      iterations=fit$iterations, mcmc_se=fit$mc.se)
  if (!is.null(fit$sample)) {
    diagnostics$ess <- coda::effectiveSize(fit$sample)
    diagnostics$geweke <- coda::geweke.diag(fit$sample)
  }
  if (!dependent) {
    p <- plogis(theta[1L] + if (spec$cov) theta[2L]*input$x else 0*input$x)
    return(list(prob=p,draws=matrix(p,1),estimates=estimates,ergm_diagnostics=diagnostics))
  }
  known <- input$mat
  known[is.na(known)] <- 0
  # Starting zeros are sampler initialization. The missing entries can all toggle.
  start <- ergm_network(known, input$lead)
  p_draws <- simulate_edges(start,spec,theta,config$predictive_draws,seed+21,
              config$ergm_mcmc_interval, config$ergm_mcmc_burn,
              free=input$pairs[!input$observed,,drop=FALSE])
  stopifnot(all(sweep(p_draws[,input$observed,drop=FALSE],2,input$y[input$observed],"-")==0))
  # A Jeffreys half-count stabilizes Monte Carlo zeros in scoring.
  p <- (colSums(p_draws)+.5)/(nrow(p_draws)+1)
  diagnostics$completion_density_ess <- coda::effectiveSize(rowMeans(p_draws[,!input$observed,drop=FALSE]))
  replicated <- if (keep) simulate_edges(start,spec,theta,config$gof_draws,seed+22,
                  config$ergm_mcmc_interval, config$ergm_mcmc_burn) else NULL
  diagnostics$rep_density_ess <- if (keep) coda::effectiveSize(rowMeans(replicated)) else NA_real_
  list(prob=p, replicated=replicated, estimates=estimates, ergm_diagnostics=diagnostics)
}

