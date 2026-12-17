from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import anndata as ad
import commot as ct
c=Path(sys.argv[1])
p=json.loads((c/'PROTOCOL.json').read_text())
g=pd.Index(pd.read_csv(c/'genes.tsv',header=None)[0])
lr=pd.read_csv(c/'COMMON_LR.tsv',sep='\t')
names=sorted(set(lr.ligand)|set(lr.receptor))
bars=pd.read_csv(c/'barcodes.tsv',header=None)[0]
xy=pd.read_csv(c/'coordinates.tsv',sep='\t',index_col=0).loc[bars]
x=np.load(c/'native_CP10000.npy')[:,g.get_indexer(names)]
a=ad.AnnData(np.log1p(x).astype(float))
a.var_names=names
a.obs_names=bars.tolist()
a.obsm['spatial']=xy[['pxl_col','pxl_row']].to_numpy(float)
db=lr[['ligand','receptor']].assign(pathway='custom')
ct.tl.spatial_communication(a,database_name='common_pilot',df_ligrec=db,
    dis_thr=p['radius_pixels'],heteromeric=False,pathway_sum=False,cot_nitermax=10000)
a.write_h5ad(c/'TRANSPORT.tmp.h5ad')
(c/'TRANSPORT.tmp.h5ad').replace(c/'TRANSPORT.h5ad')

