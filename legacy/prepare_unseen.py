from pathlib import Path
import gzip
import sys
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread, mmwrite
from scipy.spatial.distance import cdist

def main():
    base=Path(__file__).resolve().parent
    ref=Path('./isofuse_data/pdac_benchmark_20261123_v1')
    donor=sys.argv[1]
    assert donor.startswith('U') and donor[1:].isdigit()
    genes=pd.read_csv(ref/'processed/reference/genes.tsv',header=None)[0]
    types=pd.read_json(base/'frozen/composition/models/type_MAE_correction/MODEL.json',typ='series')['types']
    gene_index=pd.Index(genes)
    file=base/'external_sources'/f'GSE202051_{donor}.npz'
    provenance=json.loads((base/'external_sources/GSE202051_source.json').read_text())
    entry=next(x for x in provenance['selected'] if x['donor']==donor)
    assert donor not in provenance['previously_used']
    assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==entry['sha256']
    raw_files=[file,base/'external_sources/GSE202051_source.json']
    with np.load(file,allow_pickle=False) as z:
        symbols=z['genes']
        cell_types=z['cell_types']
        assert pd.Index(z['barcodes']).is_unique
        cells=sparse.csr_matrix((z['count'],z['idx'],z['ptr']),shape=(len(cell_types),len(symbols))).T.tocsc()
    dataset=f'GSE202051/{donor}'
    scope='external patient and platform; semi-synthetic communication labels'
    mapping=provenance['mapping']
    seeds=(2026120700+int(donor[1:]),)
    pools=[np.flatnonzero(cell_types==label) for label in types]
    rows=gene_index.get_indexer(symbols)
    cols=np.flatnonzero(rows>=0)
    transfer=sparse.csr_matrix((np.ones(len(cols)),(rows[cols],cols)),shape=(len(genes),len(symbols)))
    cells=(transfer @ cells).tocsc()
    hvg=(base/'frozen/composition/HVG.txt').read_text().splitlines()
    coverage=len(set(symbols)&set(hvg))/len(hvg)
    assert coverage>=.95,coverage
    lr=pd.read_csv(base/'frozen/composition/LR_registry.tsv',sep='\t')
    lr=lr[lr.ligand.isin(genes)&lr.receptor.isin(genes)].reset_index(drop=True)
    cases=[]

    for seed in seeds:
        rng=np.random.default_rng(seed)
        name=f'heldout_{donor}_{seed}'
        dest=base/'cases'/name
        dest.mkdir(parents=True,exist_ok=True)
        truth=base/'truth'/name
        truth.mkdir(parents=True,exist_ok=True)
        xy=np.indices((16,16)).reshape(2,-1).T.astype(float)
        n=len(xy)
        centers=xy[rng.integers(n,size=(len(types),3))]
        distance=((xy[:,None,None,:]-centers[None,:,:,:])**2).sum(-1)
        intensity=np.exp(-distance/18).sum(-1)
        prior=np.sqrt(np.array([len(p) for p in pools]))
        weights=(.18+intensity)*prior
        np.divide(weights,weights.sum(1,keepdims=True),out=weights)
        counts_by_type=np.vstack([rng.multinomial(12,p) for p in weights])
        i=[]; j=[]
        for k,p in enumerate(pools):
            s=np.repeat(np.arange(n),counts_by_type[:,k])
            if s.size:
                i.extend(rng.choice(p,size=len(s),replace=True))
                j.extend(s)
        incidence=sparse.csr_matrix((np.ones(len(i)),(i,j)),shape=(cells.shape[1],n))
        y=(cells@incidence).T.toarray().astype(np.int32)
        c=counts_by_type/12
        li=gene_index.get_indexer(lr.ligand)
        ri=gene_index.get_indexer(lr.receptor)
        detectable=(y[:,li]>0).mean(0)>=.10
        detectable&=(y[:,ri]>0).mean(0)>=.10
        active_lr=lr.loc[detectable].reset_index(drop=True)
        li,ri=li[detectable],ri[detectable]
        assert len(active_lr)>=40
        measured=np.flatnonzero((c>0).sum(0)>=18)
        pairs=np.array([(s,t) for s in measured for t in measured if s!=t])
        d=cdist(xy,xy)
        adj=(d>0)&(d<=1.45)
        chosen=[]
        reserved=set()
        base_rate=[]
        norm=10000*y/np.maximum(y.sum(1,keepdims=True),1)
        for source,target in pairs:
            loc_s,loc_t=np.flatnonzero(c[:,source]),np.flatnonzero(c[:,target])
            base_rate.append(np.vstack((np.log1p(norm[np.ix_(loc_s,li)].mean(0)),
                                        np.log1p(norm[np.ix_(loc_t,ri)].mean(0)))).T)
        base_rate=np.array(base_rate)
        for idx in rng.permutation(len(active_lr)):
            l,r=li[idx],ri[idx]
            if l==r or l in reserved or r in reserved:
                continue
            pair_order=rng.permutation(len(pairs))
            for pair_index in pair_order:
                s,t=pairs[pair_index]
                hotspot=xy[rng.integers(n)]
                zone=((xy-hotspot)**2).sum(1)<=30
                send=(c[:,s]>0)&zone
                recv=(c[:,t]>0)&(adj@send>0)
                if send.sum()>=10 and recv.sum()>=10:
                    chosen.append((idx,pair_index,send,recv))
                    reserved.update([l,r])
                    break
            if len(chosen)>=36:
                break
        assert len(chosen)>=20
        labels=np.zeros((len(active_lr),len(types),len(types)),dtype=bool)
        pe={ (idx,p) for idx,p,_,_ in chosen}
        hard=[]
        for idx,p,send,recv in chosen:
            s,t=pairs[p]
            labels[idx,s,t]=True
            l,r=li[idx],ri[idx]
            ls=y[send,l]; rs=y[recv,r]
            y[send,l]+=rng.poisson(1.5*np.maximum(ls,1)*np.sqrt(c[send,s]))
            y[recv,r]+=rng.poisson(1.5*np.maximum(rs,1)*np.sqrt(c[recv,t]))
            near=np.linalg.norm(base_rate[p]-base_rate[p,idx],axis=1)
            negatives=[neg for neg in np.argsort(near,kind='stable') if (neg,p) not in pe
                       and li[neg] not in reserved and ri[neg] not in reserved][:3]
            assert len(negatives)==3
            for neg in negatives:
                hard.append({'positive_lr':active_lr.interaction_name[idx],
                             'negative_lr':active_lr.interaction_name[neg],
                             'sender':types[s],'receiver':types[t],
                             'sender_mean_proportion':c[:,s].mean(),
                             'receiver_mean_proportion':c[:,t].mean(),
                             'baseline_log_expression_distance':float(near[neg])})
        barcode=[f'spot{k:04d}' for k in range(n)]
        for fn in ('barcodes.txt','barcodes.tsv'):
            (dest/fn).write_text('\n'.join(barcode)+'\n')
        genes.to_csv(dest/'genes.tsv',index=False,header=False)
        pd.DataFrame(xy*100,columns=['pxl_col','pxl_row'],index=barcode).to_csv(dest/'coordinates.tsv',sep='\t')
        active_lr.to_csv(dest/'COMMON_LR.tsv',sep='\t',index=False)
        active_lr[['ligand','receptor']].to_csv(dest/'COMMON_LR.csv',index=False)
        mmwrite(dest/'counts.mtx',sparse.coo_matrix(y.T))
        cp=(10000*y/np.maximum(y.sum(1,keepdims=True),1)).astype(np.float32)
        np.save(dest/'native_CP10000.npy',cp)
        pd.DataFrame(c,columns=types,index=barcode).to_csv(truth/'composition.tsv',sep='\t')
        pd.DataFrame(hard).to_csv(truth/'matched_pairs.tsv',sep='\t',index=False)
        np.savez_compressed(truth/'truth.npz',types=types,lr=active_lr.interaction_name.to_numpy(dtype=str),labels=labels)
        cases.append(dict(case=name,donor=donor,seed=seed,spots=n,pairs=len(active_lr),positive_events=int(labels.sum()),hard_pairs=len(hard),directory=str(dest)))
    report=dict(dataset=dataset,scope=scope,primary_feature_coverage_pass=coverage>=.95,type_mapping=mapping,frozen_HVG_coverage=coverage,simulation='16 by 16 spots, 12 sampled cells per spot, positive spatial perturbation on disjoint ligand and receptor genes, same-cell-type-pair nearest baseline-expression negatives',prediction_fitting=False,annotated_cells=sum(map(len,pools)),type_counts=dict(zip(types,map(len,pools))),cases=cases)
    (base/f'{donor}_SIMULATION_MANIFEST.json').write_text(json.dumps(report,indent=2)+'\n')
    pd.DataFrame(cases)[['directory']].to_csv(base/f'{donor}_cases.tsv',sep='\t',index=False)
    for manifest,files in [(f'{donor}_DESIGN.sha256',[Path(__file__), base/f'{donor}_SIMULATION_MANIFEST.json', *sorted((base/'truth').glob(f'heldout_{donor}_*/*')),*raw_files])]:
        (base/manifest).write_text(''.join(f'{hashlib.file_digest(p.open("rb"),"sha256").hexdigest()}  {p.relative_to(base)}\n' for p in files))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()




