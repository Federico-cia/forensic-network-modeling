capture_amen_draws <- function(callback) {
  # Version-scoped observation hook. The package's transition kernel is unchanged.
  fit <- amen::ame
  code <- body(fit)
  loop <- which(vapply(as.list(code)[-1L], function(x)
    is.call(x) && identical(x[[1]], as.name("for")) && identical(x[[2]], quote(s)),
    logical(1))) + 1L
  stopifnot(length(loop) == 1L)
  steps <- code[[loop]][[4L]]
  save <- which(vapply(as.list(steps)[-1L], function(x)
    is.call(x) && identical(x[[1]], as.name("if")) &&
      identical(x[[2]], quote(s %% odens == 0 & s > burn)), logical(1))) + 1L
  stopifnot(length(save) == 1L)
  block <- as.list(steps[[save]][[3L]])
  position <- which(vapply(block, identical, logical(1), quote(YPS <- YPS + Ys)))
  stopifnot(length(position) == 1L)
  block <- append(block, list(quote(.retain(EZ, a, U %*% t(V), Ys))), after = position)
  steps[[save]][[3L]] <- as.call(block)
  code[[loop]][[4L]] <- steps
  body(fit) <- code
  environment(fit) <- list2env(list(.retain = callback), parent = environment(amen::ame))
  fit
}

fit_ame <- function(input, spec, config, seed, keep) {
  n <- input$n
  pairs <- input$pairs
  covariates <- if (spec$cov) array(outer(input$lead, input$lead, "+"), c(n,n,1L)) else NULL
  chains <- vector("list", config$chains)
  probabilities <- vector("list", config$chains)
  additive <- vector("list", config$chains)
  effect <- numeric(input$m)
  train <- input$observed
  for (chain in seq_along(chains)) {
    size <- floor((config$ame_burn + config$ame_scan) / config$ame_thin) -
      floor(config$ame_burn / config$ame_thin)
    p <- replicate(size, numeric(input$m))
    a <- matrix(0, n, size)
    replicated <- numeric(input$m)
    interaction_norm <- numeric(size)
    draw <- 0L
    callback <- function(eta, nodal, interaction, ysim) {
      draw <<- draw + 1L
      p[, draw] <<- pnorm(eta[pairs])
      a[, draw] <<- nodal
      replicated <<- replicated + ysim[pairs]
      interaction_norm[draw] <<- sqrt(mean(interaction[pairs]^2))
    }
    prior <- if (is.null(spec$prior)) list() else spec$prior
    fit <- capture_amen_draws(callback)(input$mat, Xdyad = covariates, family = "bin",
                 R = spec$rank, nvar = spec$additive, symmetric = TRUE,
                 seed = seed + chain, nscan = config$ame_scan, burn = config$ame_burn,
                 odens = config$ame_thin, plot = FALSE, print = FALSE, gof = FALSE, prior = prior)
    stopifnot(draw == size, isTRUE(all.equal(replicated/draw, fit$YPM[pairs])),
              isTRUE(all.equal(as.numeric(rowMeans(a)), as.numeric(fit$APM))))
    beta <- as.matrix(fit$BETA)
    observed_prob <- pmin(pmax(p[train, , drop=FALSE], 1e-12), 1-1e-12)
    score <- colSums(input$y[train]*log(observed_prob) + (1-input$y[train])*log1p(-observed_prob))
    columns <- cbind(intercept = beta[, 1L], log_lik = score,
                     mean_probability = colMeans(p))
    if (spec$cov) columns <- cbind(columns, leadership = beta[, 2L])
    if (spec$additive) columns <- cbind(columns, nodal_variance = fit$VC[, 1L])
    if (spec$rank > 0) {
      columns <- cbind(columns, interaction_rms = interaction_norm)
      effect <- effect + fit$ULUPM[pairs] / config$chains
    }
    chains[[chain]] <- columns
    probabilities[[chain]] <- t(p)
    additive[[chain]] <- t(a)
  }
  probabilities <- do.call(rbind, probabilities)
  list(prob = colMeans(probabilities), draws = probabilities, chains = chains,
       additive = if (spec$additive) do.call(rbind, additive) else NULL,
       interaction_mean = if (spec$rank > 0L) effect else NULL)
}

