main <- function(){
 m0 <- read.delim(commandArgs(trailingOnly=TRUE)[1],check.names=FALSE);stopifnot(nrow(m0)>=1)
 lock <- file.path(m0$directory[1],'.MUSIC_STAGE_LOCK')
 while(!dir.create(lock,showWarnings=FALSE))Sys.sleep(1)
 on.exit(unlink(lock,recursive=TRUE),add=TRUE)
 if(file.exists(file.path(m0$directory[1],'MUSIC_COMPLETE.txt')) && file.exists(file.path(m0$directory[1],'ADROIT_COMPLETE.txt'))){cat('REUSE_COMPLETED_NATIVE_MUSIC',m0$directory[1],'\n');return(invisible(NULL))}
 pool <- './isofuse_data/ab_fusion_exploration_20261204/spacci_order_validation_20261206/music_slots'
 dir.create(pool,recursive=TRUE,showWarnings=FALSE);slot <- NULL
 while(is.null(slot)){for(i in 1:8){s<-file.path(pool,as.character(i));if(dir.create(s,showWarnings=FALSE)){slot<-s;break}};if(is.null(slot))Sys.sleep(1)}
 on.exit(unlink(slot,recursive=TRUE),add=TRUE)
.libPaths(c('./isofuse_data/pdac_benchmark_20261123_v1/envs/reference_adaptation_R_v1/library',.libPaths()))
suppressPackageStartupMessages({library(MuSiC);library(SingleCellExperiment);library(Matrix);library(AdRoit)})
r<-'./isofuse_data/pdac_benchmark_20261123_v1';b<-'./isofuse_data/ab_fusion_exploration_20261204/spacci_order_validation_20261206/frozen/composition';m<-read.delim(commandArgs(trailingOnly=TRUE)[1],check.names=FALSE)
x<-readMM(file.path(r,'processed/reference/development_counts.mtx'));meta<-read.delim(file.path(r,'processed/reference/development_cells.tsv'),row.names=1,check.names=FALSE);genes<-readLines(file.path(r,'processed/reference/genes.tsv'));rownames(x)<-genes;colnames(x)<-rownames(meta)
sce<-SingleCellExperiment(assays=list(counts=as(x,'CsparseMatrix')),colData=S4Vectors::DataFrame(cell_type=as.character(meta$benchmark_type),donor=as.character(meta$sample_id),row.names=rownames(meta)));rm(x);gc()
ref<-readRDS(file.path(b,'ADROIT.rds'));hvg<-readLines(file.path(b,'HVG.txt'));e<-new.env(parent=asNamespace('AdRoit'));e$detectCores<-function(...)4L;est<-AdRoit::AdRoit.est;environment(est)<-e;stopifnot(identical(body(est),body(AdRoit::AdRoit.est)))
for(i in seq_len(nrow(m))){d<-m$directory[i];y<-as.matrix(readMM(file.path(d,'counts.mtx')));rownames(y)<-genes;colnames(y)<-readLines(file.path(d,'barcodes.txt'))
 if(!file.exists(file.path(d,'ADROIT_COMPLETE.txt'))){set.seed(20261124);z<-est(bulk.sample=y[hvg,,drop=FALSE],single.ref=ref,use.refvar=FALSE,per.sample.adapt=FALSE,init.est.method='nnls',lambda=1,silent=TRUE);stopifnot(all(is.finite(z)),all(z>=-1e-10),all(abs(colSums(z)-1)<1e-7));saveRDS(z,file.path(d,'ADROIT_NATIVE_RAW.rds'));write.table(t(z),file.path(d,'ADROIT_PROPORTIONS.tsv'),sep=intToUtf8(9),quote=FALSE,col.names=NA);writeLines('PASS',file.path(d,'ADROIT_COMPLETE.txt'))}
 if(!file.exists(file.path(d,'MUSIC_COMPLETE.txt'))){set.seed(20261124);z<-MuSiC::music_prop(bulk.mtx=y,sc.sce=sce,clusters='cell_type',samples='donor',select.ct=sort(unique(meta$benchmark_type)),verbose=TRUE);p<-z$Est.prop.weighted;stopifnot(all(is.finite(p)),all(p>=0),all(abs(rowSums(p)-1)<1e-6));saveRDS(z,file.path(d,'MUSIC_NATIVE_RESULT.rds'));write.table(p,file.path(d,'MUSIC_PROPORTIONS.tsv'),sep=intToUtf8(9),quote=FALSE,col.names=NA);writeLines('PASS',file.path(d,'MUSIC_COMPLETE.txt'))}
 rm(y);gc();cat('NATIVE_COMPOSITION_DONE',d,'\n');flush.console()
}

}
main()
