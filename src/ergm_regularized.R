simulate_statistics <- function(nw, spec, theta, draws, seed, interval, burn, free=NULL) {
  constraint <- if (is.null(free)) ~. else ~fixallbut(free)
  as.matrix(stats::simulate(ergm_formula(nw,spec),coef=theta,nsim=draws,seed=seed,
    constraints=constraint,output="stats",sequential=TRUE,
    control=ergm::control.simulate.formula(MCMC.prop=~sparse,MCMC.burnin=burn,
                                          MCMC.interval=interval)))
}

fit_ergm_regularized <- function(input,spec,config,seed,keep) {
  n <- input$n
  missing <- input$pairs[!input$observed,,drop=FALSE]
  observed <- input$mat
  observed[is.na(observed)] <- 0
  set.seed(seed)
  p <- mean(input$y,na.rm=TRUE)
  independent <- graph_matrix(rbinom(input$m,1,p),input$pairs,n)
  known <- ergm_network(observed,input$lead)
  start <- ergm_network(independent,input$lead)
  # Normal priors on raw coefficient scales for the degree and closure terms.
  center <- c(qlogis(p),0,0,if(spec$cov) 0)
  precision <- 1/c(2,.55,.18,if(spec$cov) .8)^2
  theta <- center
  steps <- min(config$ergm_iterations,20L)
  sample <- max(54L,round(config$ergm_sample/3))
  interval <- max(300L,as.integer(config$ergm_mcmc_interval*.6))
  burn <- max(6000L,config$ergm_mcmc_burn %/% 2L)
  trace <- matrix(NA_real_, steps, 4L, dimnames=list(NULL,c("score_max","score_scaled_max",
                                                          "unconditional_density","conditional_density")))
  history <- matrix(0,steps,length(theta))
  for (iter in seq_len(steps)) {
    un <- simulate_statistics(start,spec,theta,sample,seed+20L*iter,interval,burn)
    ob <- simulate_statistics(known,spec,theta,sample,seed+20L*iter+1L,interval,burn,missing)
    score <- colMeans(ob) - colMeans(un) - precision*(theta-center)
    information <- cov(un)+diag(precision)
    direction <- drop(solve(information,score))
    # Bound one iteration in coefficient units before decreasing the gain.
    fraction <- min(1,min(c(.22,.32,.11,if(spec$cov) .16)/pmax(abs(direction),1e-8)))
    gain <- .65/sqrt(1+(iter-1L)/4)
    theta <- theta + direction*fraction*gain
    trace[iter,] <- c(max(abs(score)),max(abs(score)/sqrt(diag(information))),
      mean(un[,1])/input$m,mean(ob[,1])/input$m)
    history[iter,] <- theta
  }
  theta <- colMeans(tail(history,5))
  un <- simulate_statistics(start,spec,theta,sample*2L,seed+503L,interval,burn)
  ob <- simulate_statistics(known,spec,theta,sample*2L,seed+504L,interval,burn,missing)
  score <- colMeans(ob)-colMeans(un)-precision*(theta-center)
  curvature <- cov(un)-cov(ob)+diag(precision)
  stable <- all(eigen(curvature,symmetric=TRUE,only.values=TRUE)$values > 0)
  se <- if (stable) sqrt(diag(solve(curvature))) else rep(NA_real_,length(theta))
  estimates <- data.frame(term=colnames(un),estimate=theta,uncertainty=se,
    lower=theta-1.96*se,upper=theta+1.96*se)
  predicted <- simulate_edges(known,spec,theta,config$predictive_draws,seed+510L,
    config$ergm_mcmc_interval,config$ergm_mcmc_burn,free=missing)
  stopifnot(all(sweep(predicted[,input$observed,drop=FALSE],2,input$y[input$observed],"-")==0))
  replicated <- if (keep) simulate_edges(start,spec,theta,config$gof_draws,seed+511L,
    config$ergm_mcmc_interval,config$ergm_mcmc_burn) else NULL
  diagnostics <- list(failure=FALSE,iterations=steps,trace=trace,
    warnings=if(stable) "Fixed-budget penalized observed-score fit; approximate Laplace uncertainty." else
      "Fixed-budget penalized observed-score fit; curvature was indefinite, intervals omitted.",
    min_ess_unconditional=min(coda::effectiveSize(coda::as.mcmc(un))),
    score_scaled_max=max(abs(score)/sqrt(diag(cov(un)+diag(precision)))),
    completion_density_ess=coda::effectiveSize(rowMeans(predicted[,!input$observed,drop=FALSE])),
    rep_density_ess=if(keep)coda::effectiveSize(rowMeans(replicated)) else NA_real_)
  list(prob=(colSums(predicted)+.5)/(nrow(predicted)+1),replicated=replicated,
    estimates=estimates,ergm_diagnostics=diagnostics)
}

