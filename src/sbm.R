block_index <- function(a, b, k) pmin(a,b) + (pmax(a,b)-1L)*k

initial_partition <- function(input, k, seed) {
  set.seed(seed)
  a <- input$mat
  a[is.na(a)] <- 0
  # The observed-edge matrix only initializes the chain. Counts use the mask.
  degree <- rowSums(a) + mean(rowSums(a)) + 1
  eig <- eigen(a / sqrt(outer(degree, degree)), symmetric = TRUE)
  cols <- order(abs(eig$values), decreasing = TRUE)[seq_len(k)]
  x <- eig$vectors[, cols, drop = FALSE]
  kmeans(x, k, nstart = 8, iter.max = 40)$cluster
}

fit_bayes_sbm <- function(input, spec, config, seed) {
  n <- input$n
  pairs <- input$pairs
  # Only n occupied groups can occur on n vertices. Keep one empty representative for CRP moves.
  k <- if (spec$dp) n else spec$k
  a <- spec$a
  b <- spec$b
  draws <- vector("list", config$chains)
  chain_stats <- vector("list", config$chains)
  co <- matrix(0, n, n)
  labels <- list()
  one <- which(input$y == 1)
  zero <- which(input$y == 0)
  for (chain in seq_len(config$chains)) {
    z <- initial_partition(input, if (spec$dp) (3L + chain) else k, seed + chain)
    count <- tabulate(z, k)
    successes <- matrix(0, k, k)
    failures <- successes
    idx <- block_index(z[pairs[,1]], z[pairs[,2]], k)
    successes[] <- tabulate(idx[one], k*k)
    failures[] <- tabulate(idx[zero], k*k)
    kept <- floor(config$sbm_scan / config$sbm_thin)
    out <- matrix(0, kept, input$m)
    trace <- matrix(0, kept, 3L, dimnames = list(NULL, c("occupied", "log_lik", "mean_probability")))
    s <- 0L
    for (iteration in seq_len(config$sbm_burn + config$sbm_scan)) {
      for (i in sample.int(n)) {
        old <- z[i]
        e <- tabulate(z[which(input$mat[i,] == 1)], k)
        f <- tabulate(z[which(input$mat[i,] == 0 & seq_len(n) != i)], k)
        neighbors <- which(e+f > 0)
        e <- e[neighbors]
        f <- f[neighbors]
        index <- block_index(old, neighbors, k)
        successes[index] <- successes[index] - e
        failures[index] <- failures[index] - f
        count[old] <- count[old] - 1L
        candidate <- if (spec$dp) c(which(count > 0), which(count == 0)[1L]) else seq_len(k)
        weights <- if (spec$dp) ifelse(count[candidate] > 0, count[candidate], spec$alpha) else
          count[candidate] + spec$alpha/k
        indices <- outer(candidate, neighbors, function(x,y) block_index(x,y,k))
        es <- matrix(successes[as.vector(indices)] + a, nrow = length(candidate))
        fs <- matrix(failures[as.vector(indices)] + b, nrow = length(candidate))
        index_e <- rep(e, each = length(candidate))
        index_f <- rep(f, each = length(candidate))
        logw <- log(weights) + rowSums(lbeta(es + index_e, fs + index_f) - lbeta(es, fs))
        z[i] <- candidate[sample.int(length(candidate), 1L, prob=exp(logw-max(logw)))]
        index <- block_index(z[i], neighbors, k)
        successes[index] <- successes[index] + e
        failures[index] <- failures[index] + f
        count[z[i]] <- count[z[i]] + 1L
      }
      if (iteration > config$sbm_burn && (iteration-config$sbm_burn) %% config$sbm_thin == 0L) {
        s <- s+1L
        idx <- block_index(z[pairs[,1]], z[pairs[,2]], k)
        used <- sort(unique(idx))
        theta <- rbeta(length(used), successes[used]+a, failures[used]+b)
        prob <- theta[match(idx, used)]
        out[s,] <- prob
        trace[s,] <- c(sum(count > 0), sum(log(prob[one])) + sum(log1p(-prob[zero])), mean(prob))
        co <- co + outer(z,z,"==")
        labels[[length(labels)+1L]] <- z
      }
    }
    draws[[chain]] <- out
    chain_stats[[chain]] <- trace
  }
  draws <- do.call(rbind, draws)
  co <- co/nrow(draws)
  distance <- vapply(labels, function(z) sum((outer(z,z,"==")-co)^2), numeric(1))
  list(prob = colMeans(draws), draws = draws, chains = chain_stats,
       co = co, membership = labels[[which.min(distance)]], labels = labels)
}

fit_classical_sbm <- function(input, spec, seed) {
  # Fixed-partition Bernoulli blockmodel; classification-likelihood local search.
  n <- input$n
  pairs <- input$pairs
  k <- spec$k
  z <- initial_partition(input, k, seed)
  observed <- input$observed
  p <- rep(mean(input$y[observed]), input$m)
  for (iter in seq_len(18L)) {
    idx <- block_index(z[pairs[,1]], z[pairs[,2]], k)
    theta <- (tabulate(idx[which(input$y == 1)], k*k) + .5) /
      (tabulate(idx[observed], k*k) + 1)
    old <- z
    for (i in seq_len(n)) {
      j <- which(!is.na(input$mat[i,]) & seq_len(n) != i)
      candidates <- if (sum(z==z[i])==1) z[i] else seq_len(k)
      l <- vapply(candidates,function(g) {
        pr <- theta[block_index(g,z[j],k)]
        sum(dbinom(input$mat[i,j],1L,pr,log=TRUE))
      }, numeric(1))
      z[i] <- candidates[which.max(l)]
    }
    if (identical(z,old)) break
  }
  idx <- block_index(z[pairs[,1]], z[pairs[,2]], k)
  levels <- sort(unique(idx))
  x <- sapply(levels, function(level) as.numeric(idx == level))
  if (spec$cov) x <- cbind(x, leadership = input$x)
  block_coef <- length(levels)
  if (spec$degree) {
    d <- outer(pairs[,1], seq_len(n), "==") + outer(pairs[,2], seq_len(n), "==")
    x <- cbind(x, d)
  }
  penalty <- c(rep(.25, block_coef), if(spec$cov) .25, if(spec$degree) rep(2,n))
  xt <- x[observed,,drop=FALSE]
  yt <- input$y[observed]
  value <- function(beta) {
    eta <- drop(xt %*% beta)
    sum(pmax(0,eta) + log1p(exp(-abs(eta))) - yt*eta) + sum(penalty*beta^2)/2
  }
  gradient <- function(beta) drop(crossprod(xt, plogis(drop(xt%*%beta))-yt)) + penalty*beta
  fit <- optim(rep(0,ncol(x)), value, gradient, method="BFGS",
               control=list(maxit=250, reltol=1e-10))
  p <- plogis(drop(x%*%fit$par))
  list(prob=p, draws=matrix(p,1), membership=z, chains=NULL,
       coefficient = if (spec$cov) setNames(fit$par[block_coef+1L],"leadership") else NULL,
       optimization_code=fit$convergence)
}

