#!/usr/bin/env python3
"""Task-macro outcomes and paired task bootstrap for same-mode evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
df=pd.read_csv(a.input)
keys=['target','learner','arm','query_task']
regular=df[df.position<4].copy()
regular['false_merge']=((regular.label==0)&(regular.predicted_link==1)).astype(int)
regular['false_split']=((regular.label==1)&(regular.predicted_link==0)).astype(int)
regular['positive']=regular.label
regular['negative']=1-regular.label
rates=regular.groupby(keys,observed=True)[['false_merge','false_split','positive','negative']].sum()
rates['fmr']=rates.false_merge/rates.negative
rates['fsr']=rates.false_split/rates.positive
rates['ba']=1-(rates.fmr+rates.fsr)/2
ids=['target','learner','arm','fold','replicate','query_id']
regular['gallery_fallback']=regular.groupby(ids,observed=True).fallback.transform('max')
regular['ranking_score']=regular.score.where(regular.gallery_fallback==0,regular.baseline_score)
regular['max_score']=regular.groupby(ids,observed=True).ranking_score.transform('max')
regular['tied']=(regular.ranking_score==regular.max_score).astype(int)
regular['correct_top']=regular.tied*regular.label
rank=regular.groupby(ids+['query_task'],observed=True)[['tied','correct_top']].sum()
rank['hit1']=rank.correct_top/rank.tied
rank=rank.groupby(keys,observed=True).hit1.mean()
rates=rates.join(rank)
no_match=df[(df.position>=4)&(df.target=='mode')].groupby(ids+['query_task'],observed=True).predicted_link.max().groupby(keys,observed=True).mean().rename('no_match_accept')
rates=rates.join(no_match)
rates.reset_index().to_csv(a.output.with_name(a.output.stem.replace('_metrics', '_task_metrics') + '.csv'), index=False)
output={}
for (target,learner), group in rates.reset_index().groupby(['target','learner']):
    baseline=group[group.arm=='E'].set_index('query_task')
    for arm, items in group.groupby('arm'):
        frame=items.set_index('query_task').sort_index(); ref=baseline.loc[frame.index]
        rng=np.random.default_rng(20261111); idx=rng.integers(0,len(frame),(10000,len(frame)))
        entry={}
        for metric in ['hit1','ba','fmr','fsr','no_match_accept']:
            values=frame[metric].to_numpy(); delta=values-ref[metric].to_numpy()
            if not np.isfinite(values).all(): continue
            entry[metric]={'value':float(values.mean()),'delta':float(delta.mean()),'paired_ci95':[float(x) for x in np.quantile(delta[idx].mean(axis=1),[.025,.975])]}
        entry['tasks']=len(frame); output[f'{target}:{learner}:{arm}']=entry

a.output.write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(output,indent=2))
