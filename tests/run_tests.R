suppressPackageStartupMessages(library(ergm))
for (f in c("data","evaluation","ame","sbm","ergm","ergm_regularized","design"))
  source(paste0("src/",f,".R"))

cat("Testing dyad masks, proper scores and structural statistics\n")
d <- read_infinito()
n <- nrow(d$y)
u <- dyads(n)
fold <- make_split(n,4101)
stopifnot(length(fold)==3486, all(table(fold)==c(697,2441,348)[names(table(fold)) %in% c("test","train","validation")]),
          sum(d$y[u])==663, isSymmetric(d$y))
input <- make_input(d,fold)
other <- d
changed <- d$y[u]
changed[fold!="train"] <- 1-changed[fold!="train"]
other$y <- graph_matrix(changed,u,n)
stopifnot(identical(make_input(other,fold),input), sum(is.na(input$y))==1045)
p <- c(.1,.4,.4,.9)
y <- c(0,1,0,1)
a <- predictive_scores(y,p)
stopifnot(abs(a[["roc_auc"]]-.875)<1e-10, abs(a[["ap"]]-5/6)<1e-10,
          abs(predictive_scores(y,rep(.5,4))[["ap"]]-.5)<1e-10)
triangle <- matrix(1,3,3)-diag(3)
stopifnot(all(triads(triangle)==c(0,0,0,1)),network_stats(triangle)[["transitivity"]]==1)
stopifnot(adjusted_rand(c(1L,1L,2L,2L),c(9L,9L,8L,8L))==1)
stopifnot(isTRUE(all.equal(exp(lbeta(3,1)-lbeta(1,1)),1/3)))

cat("Testing masked SBM counts and AME draw retention\n")
set.seed(736L)
n <- 21L
dy <- dyads(n)
groups <- rep(1:3,each=7L)
same <- groups[dy[,1]]==groups[dy[,2]]
y <- graph_matrix(rbinom(nrow(dy),1,ifelse(same,.68,.07)),dy,n)
d <- list(y=y,lead=as.numeric(seq_len(n)%%5L==0L))
fold <- make_split(n,20L)
input <- make_input(d,fold)
config <- list(chains=2L,ame_burn=15L,ame_scan=20L,ame_thin=5L,
               sbm_scan=15L,sbm_burn=14L,sbm_thin=3L)
bayes <- fit_bayes_sbm(input,sbm(3L),config,15L)
stopifnot(all(bayes$prob>0 & bayes$prob<1),isSymmetric(bayes$co),
          all(diag(bayes$co)==1),nrow(bayes$draws)==10)
latent <- fit_ame(input,ame(1L,TRUE,TRUE),config,18L,TRUE)
stopifnot(length(latent$prob)==nrow(dy),length(latent$chains)==2L,
          all(is.finite(latent$prob)),length(latent$interaction_mean)==nrow(dy))
cat("Testing constrained ERGM completions\n")
filled <- input$mat
filled[is.na(filled)] <- 0
nw <- ergm_network(filled,input$lead)
free <- input$pairs[!input$observed,,drop=FALSE]
sim <- suppressWarnings(simulate_edges(nw,ergm_spec(degree=TRUE,closure=TRUE),c(-2,0,.25),8L,
                                       312L,500L,2000L,free))
stopifnot(nrow(sim)==8L,all(sweep(sim[,input$observed,drop=FALSE],2,input$y[input$observed],"-")==0),
          any(apply(sim[,!input$observed,drop=FALSE],2,var)>0))
cat("All tests passed.\n")

