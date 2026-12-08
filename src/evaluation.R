predictive_scores <- function(y,p, threshold=.5) {
  stopifnot(length(y)==length(p), all(is.finite(p)), all(p>=0 & p<=1), all(y %in% 0:1))
  ranking <- order(p, decreasing=TRUE)
  p <- p[ranking]
  y <- y[ranking]
  positives <- sum(y)
  negatives <- length(y)-positives
  stopifnot(positives>0, negatives>0)
  ends <- which(!duplicated(p, fromLast=TRUE))
  hits <- cumsum(y)[ends]
  recall <- hits/positives
  precision <- hits/ends
  ap <- sum(diff(c(0,recall))*precision)
  auc <- (sum(rank(p)[y==1])-positives*(positives+1)/2)/(positives*negatives)
  clipped <- pmax(1e-12,pmin(1-1e-12,p))
  called <- p>=threshold
  tp <- sum(y[called])
  c(roc_auc=auc, ap=ap, log_loss=-mean(ifelse(y==1,log(clipped),log1p(-clipped))),
    brier=mean((p-y)^2), prevalence=mean(y), precision=if (sum(called)) tp/sum(called) else NA_real_,
    recall=tp/positives, threshold=threshold, n=length(y), positives=positives)
}

choose_threshold <- function(y,p) {
  order <- order(p, decreasing=TRUE)
  y <- y[order]
  p <- p[order]
  n <- which(!duplicated(p,fromLast=TRUE))
  p[n[which.max(2*cumsum(y)[n]/(n+sum(y)))]]
}

triads <- function(a) {
  n <- nrow(a)
  d <- rowSums(a)
  edges <- sum(d)/2
  triangle <- round(sum((a%*%a)*a)/6)
  wedge <- sum(choose(d,2)) - 3*triangle
  single <- edges*(n-2) - 2*wedge - 3*triangle
  c(empty=choose(n,3)-single-wedge-triangle, single=single,
    wedge=wedge, triangles=triangle)
}

network_stats <- function(a,group=NULL) {
  graph <- igraph::graph_from_adjacency_matrix(a, mode="undirected")
  d <- rowSums(a)
  t <- triads(a)
  local <- igraph::transitivity(graph, type="local", isolates="zero")
  comp <- igraph::components(graph)$csize
  stats <- c(density=mean(a[upper.tri(a)]), degree_sd=sd(d), max_degree=max(d),
    transitivity=if (sum(choose(d,2))) 3*t[["triangles"]]/sum(choose(d,2)) else 0,
    mean_clustering=mean(local), t, components=length(comp),
    largest_component=max(comp), degree_assortativity=igraph::assortativity_degree(graph,directed=FALSE))
  if (!is.null(group)) {
    pairs <- dyads(nrow(a))
    same <- group[pairs[,1]]==group[pairs[,2]]
    stats <- c(stats, within_locale=mean(a[pairs][same])-mean(a[pairs][!same]))
  }
  stats
}

adjusted_rand <- function(a,b) {
  joint <- table(a,b)
  all <- choose(length(a),2)
  aa <- sum(choose(rowSums(joint),2))
  bb <- sum(choose(colSums(joint),2))
  expected <- aa*bb/all
  divisor <- (aa+bb)/2-expected
  if (divisor==0) return(as.numeric(identical(outer(a,a,"=="),outer(b,b,"=="))))
  (sum(choose(joint,2))-expected)/divisor
}

sample_replicates <- function(fit,m,nsim,seed) {
  if (!is.null(fit$replicated)) return(fit$replicated)
  set.seed(seed)
  draws <- fit$draws[sample.int(nrow(fit$draws),nsim,replace=nsim>nrow(fit$draws)),,drop=FALSE]
  matrix(rbinom(length(draws),1,draws), ncol=m)
}

chain_report <- function(chains) {
  if (is.null(chains)) return(NULL)
  samples <- lapply(seq_len(ncol(chains[[1]])), function(i) do.call(cbind,lapply(chains,"[",,i)))
  result <- t(vapply(samples,function(x) c(
    mean=mean(x), q025=unname(quantile(x,.025)), q975=unname(quantile(x,.975)),
    rhat=posterior::rhat(x), ess_bulk=posterior::ess_bulk(x), ess_tail=posterior::ess_tail(x)),
    numeric(6)))
  data.frame(term=colnames(chains[[1]]), result, row.names=NULL)
}

block_summary <- function(p, pairs, membership) {
  k <- length(unique(membership))
  level <- match(membership, sort(unique(membership)))
  id <- block_index(level[pairs[,1]],level[pairs[,2]],k)
  by_group <- aggregate(p, list(block_pair=id), mean)
  data.frame(first=(by_group$block_pair-1L)%%k+1L,
             second=(by_group$block_pair-1L)%/%k+1L,
             probability=by_group$x, dyads=as.numeric(table(id)))
}

