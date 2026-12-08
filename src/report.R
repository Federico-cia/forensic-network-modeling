palette <- c(AME="#08707F",SBM="#A44A00",ERGM="#734D98",Baseline="#566170")

save_figure <- function(dir,name,drawing,width=8.2,height=4.4) {
  grDevices::pdf(file.path(dir,paste0(name,".pdf")),width,height,useDingbats=FALSE)
  tryCatch(drawing(),finally=dev.off())
  grDevices::png(file.path(dir,paste0(name,".png")),width=width,height=height,
                 units="in",res=220,type="cairo",bg="white")
  tryCatch(drawing(),finally=dev.off())
}

paper_numbers <- function(dir, selected, sim, checks, chain, group_fit, observed, test, coef, fit_info) {
  f <- function(x, digits=3L) ifelse(is.finite(x),sprintf(paste0("%.",digits,"f"),x),"--")
  tex <- function(...) paste0(...,collapse="")
  means <- aggregate(cbind(roc_auc,ap,log_loss,brier,precision,recall)~family+cov,
    data=selected,FUN=function(x) mean(x,na.rm=TRUE),na.action=na.pass)
  sd_log <- aggregate(log_loss~family+cov,selected,sd)
  means$sd <- sd_log$log_loss
  counts <- table(paste(selected$family,selected$cov))
  means$n <- as.integer(counts[paste(means$family,means$cov)])
  means <- means[order(means$cov,means$log_loss),]
  val <- c(
    tex("\\newcommand{\\StudySplits}{",length(unique(test$seed)),"}"),
    tex("\\newcommand{\\Edges}{",round(observed["density"]*choose(84,2)),"}"),
    tex("\\newcommand{\\Density}{",f(observed["density"]),"}"),
    tex("\\newcommand{\\Transitivity}{",f(observed["transitivity"]),"}"),
    tex("\\newcommand{\\DegreeSD}{",f(observed["degree_sd"]),"}"),
    tex("\\newcommand{\\DegreeMax}{",f(observed["max_degree"],0),"}"),
    tex("\\newcommand{\\Triangles}{",f(observed["triangles"],0),"}"),
    tex("\\newcommand{\\MeanClustering}{",f(observed["mean_clustering"]),"}"),
    tex("\\newcommand{\\GroupContrast}{",f(observed["within_locale"]),"}"),
    tex("\\newcommand{\\Components}{",f(observed["components"],0),"}"),
    tex("\\newcommand{\\DegreeAssort}{",f(observed["degree_assortativity"]),"}"))
  if (nrow(means)) {
    for (r in c(FALSE,TRUE)) {
      d <- means[means$cov==r,]
      if (!nrow(d)) next
      tag <- if(r) "Role" else "Blind"
      val <- c(val,tex("\\newcommand{\\Best",tag,"Family}{",d$family[1],"}"),
        tex("\\newcommand{\\Best",tag,"Loss}{",f(d$log_loss[1]),"}"))
    }
  }
  writeLines(val,file.path(dir,"numbers.tex"))
  rows <- function(data,path) writeLines(c(apply(data,1,function(x) paste(paste(x,collapse=" & "),"\\\\")),"\\bottomrule"),
                                         file.path(dir,path))
  if (nrow(means)) rows(data.frame(means$family,ifelse(means$cov,"Role-informed","Topology-only"),
    f(means$roc_auc),f(means$ap),f(means$log_loss),f(means$sd),f(means$brier),means$n),"predictive.tex")
  if (nrow(sim)) {
    sim_selected <- sim[sim$selected,]
    sm <- aggregate(cbind(log_loss,ap)~scenario+family,sim_selected,mean)
    counts <- table(paste(sim_selected$scenario,sim_selected$family))
    rows(data.frame(sm$scenario,sm$family,f(sm$log_loss),f(sm$ap),
      as.integer(counts[paste(sm$scenario,sm$family)])),"simulation.tex")
  } else writeLines(c("\\multicolumn{5}{l}{No simulation results in this profile.} \\\\","\\bottomrule"),file.path(dir,"simulation.tex"))
  selected_first <- selected[selected$seed==min(test$seed) & !selected$cov,]
  if (nrow(checks) && nrow(selected_first)) {
    stat <- c("density","degree_sd","transitivity","triangles","within_locale")
    show <- data.frame(statistic=c("Density","Degree SD","Transitivity","Triangles","Locale contrast"),
                       observed=f(observed[stat],c(3L,2L,3L,0L,3L)))
    for (family in c("AME","SBM","ERGM")) {
      replica <- checks[checks$model %in% selected_first$model[selected_first$family==family],stat,drop=FALSE]
      show[[family]] <- if (nrow(replica)) vapply(names(replica),function(key) {
        x <- replica[[key]]
        digits <- switch(key,triangles=0L,degree_sd=2L,3L)
        paste0(f(median(x),digits)," [",f(quantile(x,.05),digits),", ",f(quantile(x,.95),digits),"]")
      },character(1)) else "--"
    }
    rows(show,"gof.tex")
  }
  write.csv(means,file.path(dir,"selected-summary.csv"),row.names=FALSE)
}

report_results <- function(output,data,config,profile) {
  file <- list.files(output,"^(real|sim)-.*[.]rds$",full.names=TRUE)
  stopifnot(length(file)>0L)
  records <- lapply(file,readRDS)
  real <- Filter(function(x) x$scenario=="infinito",records)
  stopifnot(length(real)>0L)
  study <- Filter(function(x) x$scenario!="infinito",records)
  first <- real[[which.min(vapply(real,"[[",integer(1),"seed"))]]
  pull <- function(records,name) bind(lapply(records,function(x) {
    d <- x[[name]]
    if (is.null(d) || nrow(d)==0L) return(NULL)
    cbind(seed=x$seed,scenario=x$scenario,d)
  }))
  dirs <- file.path(output,c("figures","tables","metrics","diagnostics"))
  for (dir in dirs) dir.create(dir,showWarnings=FALSE,recursive=TRUE)
  names(dirs) <- c("figure","table","metric","diagnostic")
  tables <- c("validation","test","calibration","gof","mcmc","ergm","memberships","invariants","block")
  all <- setNames(lapply(tables,function(n) pull(real,n)),tables)
  sim <- pull(study,"test")
  write <- function(data,dir,name) write.csv(data,file.path(dir,paste0(name,".csv")),row.names=FALSE)
  for (name in tables) write(all[[name]],if(name %in% c("validation","test","calibration"))
    dirs["metric"] else if(name %in% c("gof","mcmc","ergm")) dirs["diagnostic"] else dirs["table"],name)
  write(sim,dirs["metric"],"simulation-test")
  write(pull(study,"validation"),dirs["metric"],"simulation-validation")
  write(bind(lapply(records,function(x) as.data.frame(as.list(c(list(seed=x$seed,
    scenario=x$scenario, seconds=x$time),as.list(x$observed)))))),dirs["table"],"networks")
  selected <- all$test[all$test$selected,]
  write(selected,dirs["metric"],"selected-test")
  attempts <- bind(lapply(records,function(x) bind(lapply(names(x$fit_reports),function(n) {
    d <- x$fit_reports[[n]]
    data.frame(seed=x$seed,scenario=x$scenario,model=n,
      error=if (is.null(d$error)) "" else d$error,
      warnings=paste(c(d[["warnings"]],d$warnings_external),collapse=" | "),
      iterations=if (is.null(d$iterations)) NA_integer_ else d$iterations,
      failure=if (is.null(d$failure)) NA else d$failure,
      min_ergm_ess=if (!is.null(d$min_ess_unconditional)) d$min_ess_unconditional else
        if (is.null(d$ess)) NA else min(d$ess),
      final_scaled_score=if(is.null(d$score_scaled_max)) NA_real_ else d$score_scaled_max,
      max_abs_geweke=if (is.null(d$geweke)) NA else max(abs(d$geweke$z)),
      completion_density_ess=if (is.null(d$completion_density_ess)) NA else unname(d$completion_density_ess),
      replicated_density_ess=if (is.null(d$rep_density_ess)) NA else unname(d$rep_density_ess),
      optimization_code=if (is.null(d$optimization_code)) NA_integer_ else d$optimization_code)
  }))))
  write(attempts,dirs["diagnostic"],"fit-status")
  paths <- bind(lapply(records,function(x) bind(lapply(names(x$fit_reports),function(n) {
    trace <- x$fit_reports[[n]][["trace"]]
    if (is.null(trace)) return(NULL)
    cbind(seed=x$seed,scenario=x$scenario,model=n,iteration=seq_len(nrow(trace)),as.data.frame(trace))
  }))))
  posterior_traces <- bind(lapply(names(first$fit_reports),function(model) {
    draws <- first$fit_reports[[model]][["traces"]]
    if (is.null(draws)) return(NULL)
    bind(lapply(seq_along(draws),function(chain) {
      matrix <- draws[[chain]]
      data.frame(model=model,chain=chain,draw=rep(seq_len(nrow(matrix)),ncol(matrix)),
        term=rep(colnames(matrix),each=nrow(matrix)),value=c(matrix))
    }))
  }))
  write(posterior_traces,dirs["diagnostic"],"chain-traces-first-split")
  write(paths,dirs["diagnostic"],"ergm-score-traces")
  packages <- c("amen","ergm","network","igraph","posterior","coda","knitr","renv")
  versions <- vapply(packages,function(pkg) as.character(packageVersion(pkg)),character(1))
  writeLines(c(capture.output(sessionInfo()),"","Fitting and report package versions",
    paste(packages,versions),"",paste("Profile",profile),
    paste("Source MD5",source_md5), paste("Seeds",paste(config$seeds,collapse=", "))),
    file.path(dirs["diagnostic"],"environment.txt"))
  a <- data$y
  group <- data$locale
  pairs <- dyads(nrow(a))
  same <- group[pairs[,1]]==group[pairs[,2]]
  g <- igraph::graph_from_adjacency_matrix(a,mode="undirected")
  set.seed(100)
  louvain <- igraph::membership(igraph::cluster_louvain(g))
  rank <- order(group,-rowSums(a))
  role_match <- data$lead[pairs[,1]]==data$lead[pairs[,2]]
  eda <- data.frame(as.list(c(first$observed, edges=sum(a)/2, nodes=nrow(a), dyads=nrow(pairs),
    within_locale_density=mean(a[pairs][same]), cross_locale_density=mean(a[pairs][!same]),
    same_role_density=mean(a[pairs][role_match]), different_role_density=mean(a[pairs][!role_match]),
    louvain_modularity=igraph::modularity(g,louvain), louvain_ari=adjusted_rand(louvain,group))))
  write(eda,dirs["table"],"eda")
  centrality <- rbind(degree=igraph::degree(g), betweenness=igraph::betweenness(g,normalized=TRUE),
                      eigenvector=igraph::eigen_centrality(g)$vector)
  write(data.frame(measure=rownames(centrality),
    t(apply(centrality,1,quantile,c(0,.25,.5,.75,1)))),dirs["table"],"centrality-quantiles")
  save_figure(dirs["figure"],"eda",function() {
    par(mfrow=c(1,2),mar=c(4.0,4.0,2.4,.8),las=1)
    n <- nrow(a)
    image(seq_len(n),seq_len(n),a[rank,rev(rank)],col=c("#F2F5F7","#14677B"),
          axes=FALSE,xlab="Nodes ordered by recorded locale",ylab="Nodes",main="Meeting adjacency")
    axis(1,at=seq_len(n)[c(1,20,40,60,84)])
    axis(2,at=n+1L-c(1,20,40,60,84),labels=c(1,20,40,60,84))
    division <- cumsum(table(group))
    abline(v=division[-length(division)]+.5,h=n-division[-length(division)]+.5,col="grey64",lwd=.6)
    box()
    hist(rowSums(a),breaks=seq(0,max(rowSums(a))+4,by=4),col="#147C89",border="white",
         xlab="Number of recorded co-attendees",ylab="Individuals", main="Degree distribution")
    abline(v=mean(rowSums(a)),lwd=2,col="#A44A00")
  })
  save_figure(dirs["figure"],"prediction",function() {
    par(mfrow=c(1,2),mar=c(4.5,4.5,2.35,.8),las=1)
    for (cov in c(FALSE,TRUE)) {
      d <- selected[selected$cov==cov,]
      if (!nrow(d)) {plot.new();next}
      fam <- intersect(names(palette)[1:3],unique(d$family))
      plot(0,0,xlim=c(.6,length(fam)+.4),ylim=range(selected$log_loss)*c(.93,1.05),type="n",
           xaxt="n",xlab="Model family",ylab="Test log loss",
           main=if(cov) "Role-informed" else "Topology-only")
      axis(1,at=seq_along(fam),labels=fam)
      grid(nx=NA,ny=NULL)
      for (i in seq_along(fam)) {
        x <- d$log_loss[d$family==fam[i]]
        offsets <- if (length(x)>1L) seq(-.16,.16,length.out=length(x)) else 0
        points(i+offsets,x,pch=19,col=palette[fam[i]],cex=1.1)
        segments(i-.24,mean(x),i+.24,mean(x),col=palette[fam[i]],lwd=2.2)
      }
    }
  })
  save_figure(dirs["figure"],"calibration",function() {
    par(mfrow=c(1,2),mar=c(4.3,4.3,2.4,1),las=1)
    for (cov in c(FALSE,TRUE)) {
      d <- selected[selected$cov==cov & selected$seed==first$seed,]
      plot(0,0,type="n",xlim=c(0,1),ylim=c(0,1),xlab="Mean predicted probability",
        ylab="Recorded edge fraction",main=if(cov) "Role-informed" else "Topology-only",asp=1)
      abline(0,1,col="grey55",lty=2)
      for (i in seq_len(nrow(d))) {
        s <- first$calibration[first$calibration$model==d$model[i],]
        s <- s[order(s$predicted),]
        lines(s$predicted,s$observed,col=palette[d$family[i]],lwd=1.6)
        points(s$predicted,s$observed,col=palette[d$family[i]],pch=19,cex=.65+sqrt(s$n)/18)
      }
      legend("topleft",d$family,pch=19,col=palette[d$family],bty="n",cex=.82)
    }
  })
  if (nrow(first$gof)) save_figure(dirs["figure"],"replication",function() {
    par(mfrow=c(1,3),mar=c(4,4.1,2.3,.5),las=1)
    chosen <- first$test[first$test$selected & !first$test$cov,]
    for (stat in c("degree_sd","transitivity","within_locale")) {
      groups <- setNames(lapply(chosen$model,function(x) first$gof[first$gof$model==x,stat]),chosen$family)
      groups <- Filter(length,groups)
      if (!length(groups)) {plot.new();next}
      boxplot(groups,col=unname(adjustcolor(palette[names(groups)],.28)),outline=FALSE,
        ylim=range(c(unlist(groups),first$observed[stat])),main=switch(stat,
        degree_sd="Degree spread",transitivity="Transitivity",within_locale="Locale contrast"),
        ylab="", xlab="Model family")
      abline(h=first$observed[stat],col="#BD332B",lwd=2,lty=2)
    }
  })
  invariants <- first$internal[["ame_role_r2"]]
  block <- first$internal[["sbm_dp"]]
  if (!is.null(invariants$interaction_mean) && !is.null(block$co)) {
    save_figure(dirs["figure"],"latent",function() {
      layout(matrix(1:4,1),widths=c(3.8,.75,3.8,.75))
      scale_bar <- function(limits, colors, ticks) {
        par(mar=c(4,.05,2.4,2.7),las=1)
        value <- seq(limits[1],limits[2],length.out=length(colors))
        image(1:2,value,matrix(rep(value,each=2),nrow=2),col=colors,axes=FALSE,
              xlab="",ylab="",xaxs="i",yaxs="i")
        axis(4,at=ticks,cex.axis=.78)
        box()
      }
      z <- graph_matrix(invariants$interaction_mean,pairs,nrow(a),NA_real_)
      limit <- max(abs(z),na.rm=TRUE)
      interaction_colors <- hcl.colors(41,"Blue-Red 3")
      partition_colors <- hcl.colors(41,"Blues 3",rev=TRUE)
      par(mar=c(4,3.8,2.4,.15),las=1)
      image(z[rank,rev(rank)],zlim=c(-limit,limit),col=interaction_colors,
        axes=FALSE,xlab="Nodes ordered by locale",ylab="Nodes",main="AME posterior mean interaction",cex.main=.93)
      box()
      ticks <- pretty(c(-limit,limit),n=4)
      scale_bar(c(-limit,limit),interaction_colors,ticks[abs(ticks)<=limit])
      par(mar=c(4,3.1,2.4,.15),las=1)
      image(block$co[rank,rev(rank)],zlim=c(0,1),col=partition_colors,
        axes=FALSE,xlab="Nodes ordered by locale",ylab="Nodes",main="DP-SBM co-assignment",cex.main=.93)
      box()
      scale_bar(c(0,1),partition_colors,seq(0,1,by=.25))
    })
    dg <- t(apply(invariants$additive,2,quantile,c(.025,.5,.975)))
    save_figure(dirs["figure"],"additive",function() {
      par(mar=c(4.2,4.5,2.2,.8),las=1)
      o <- order(dg[,2])
      plot(seq_along(o),dg[o,2],pch=19,cex=.54,ylim=range(dg),xlab="Nodes ordered by posterior median",
           ylab="Additive effect on probit scale",main="AME additive effects and 95% credible intervals")
      segments(seq_along(o),dg[o,1],seq_along(o),dg[o,3],col=adjustcolor("#08707F",.55))
      abline(h=0,lty=2,col="grey50")
      points(seq_along(o),dg[o,2],pch=19,cex=.54,col="#08707F")
    },height=3.4)
    traces <- first$fit_reports[["ame_role_r2"]]$traces
    if (!is.null(traces)) save_figure(dirs["figure"],"traces",function() {
      par(mfrow=c(1,2),mar=c(4.2,4.5,2.2,.8),las=1)
      for (term in c("leadership","interaction_rms")) {
        trace <- do.call(cbind,lapply(traces,function(x) x[,term]))
        matplot(trace,type="l",lty=1,col=c("#08707F","#A44A00","#734D98","#566170"),
              xlab="Retained draw",ylab=if(term=="leadership") "Probit coefficient" else "Interaction RMS",
              main=if(term=="leadership") "Recorded leadership" else "Multiplicative interaction")
      }
    })
  }
  paper_numbers(dirs["table"],selected,sim,first$gof,first$mcmc,first$memberships,
                first$observed,all$test,first$ergm,attempts)
}

