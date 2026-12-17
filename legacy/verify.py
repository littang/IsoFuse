from pathlib import Path
import json
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import order_fusion as o
import validate

root=Path(__file__).resolve().parent
lock=validate.checked()
rec=json.loads((root/'scores/PREDICTION_LOCK.json').read_text())
source=json.loads((root/'external_sources/GSE202051_source.json').read_text())
donors={r['donor'] for r in source['selected']}
previous=set(source['previously_used'])
assert len(rec)==12 and len(donors)==3 and donors.isdisjoint(previous)
assert {r['case'].split('_')[1] for r in rec}==donors
assert source['hvg_matched']/source['hvg_total']>=.95
subprocess.run(['sha256sum','-c','--quiet','EVALUATION_CODE.sha256'],cwd=root,check=True)
subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS','ORIGINAL_REFERENCE.sha256'],cwd=root/'frozen',check=True)
for a in donors:
    subprocess.run(['sha256sum','-c','--quiet',a+'_DESIGN.sha256'],cwd=root,check=True)
changed=[]
checks=0
for r in rec:
    assert all(o.hash_file(r[key])==r[h] for key,h in [('path','sha256'),('final_scores','final_sha256'),('new_path','new_sha256')])
    assert all(o.hash_file(p)==v for p,v in r['inputs'].items())
    with np.load(r['new_path'],allow_pickle=False) as z:
        for seed in o.d.SEEDS:
            a=z[f'PriorProtected__{seed}'].reshape(-1,225)
            ranks=rankdata(a,axis=1,method='average')
            for choice in ('Joint','SpaOnly','EqualOnly'):
                s=z[f'{choice}__{seed}'].reshape(-1,225)
                assert np.array_equal(rankdata(s,axis=1,method='average'),ranks)
                checks+=1
            if r['A']=='TypeExpert':
                y=z[f'Joint__{seed}'].ravel()
                x=a.ravel()
                k=int(np.ceil(.05*len(x)))
                top_x=np.flatnonzero(x>=np.partition(x,len(x)-k)[len(x)-k])
                top_y=np.flatnonzero(y>=np.partition(y,len(y)-k)[len(y)-k])
                changed.append(dict(case=r['case'],seed=seed,old_head=len(top_x),new_head=len(top_y),
                                    boundary_inclusive_head_changed=len(np.setxor1d(top_x,top_y))))
d=pd.read_csv(root/'results/EXTERNAL_CASE_METRICS.csv')
assert len(d)==492
native=sum(line.startswith('NATIVE_COMPLETE ') for line in (root/'external_native.log').read_text().splitlines())
assert native==36 and checks==108
pd.DataFrame(changed).to_csv(root/'results/HEAD_MEMBERSHIP_CHANGES.csv',index=False)
report=dict(status='PASS',native_tool_runs=native,locked_prediction_sets=len(rec),metric_rows=len(d),
            exact_within_lr_full_rank_and_tie_checks=checks,external_donors=sorted(donors),
            overlap_with_previous_donors=[],coverage=source['hvg_matched']/source['hvg_total'],
            model_sha256=o.hash_file(root/'MODEL_LOCK.json'))
(root/'VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

