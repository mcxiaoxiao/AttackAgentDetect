#!/usr/bin/env python3
"""Evaluate same-task cross-mode negative rank against the matched positive.

Use frozen matched-gallery scores and the experiment's whole-gallery E fallback.
Aggregate allocations within query task; bootstrap paired task means. A tie gives
half credit. Repeated gallery draws and queries are not independent tasks.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'research/results/bst_redesign_20261123_candidate2/cross_mode_ranking.json'
result={}
for dataset in ('cth','ait'):
    df=pd.read_csv(ROOT/f'research/results/bst_redesign_20261123_candidate2/{dataset}_predictions.csv.gz')
    df=df[(df.target=='mode')&(df.learner=='xgb')&(df.position<4)].copy()
    keys=['fold','replicate','query_id','arm']
    df['gallery_fallback']=df.groupby(keys,observed=True).fallback.transform('max')
    df['rank_score']=df.score.where(df.gallery_fallback==0,df.baseline_score)
    pos=df[(df.label==1)&(df.same_task==1)][keys+['query_task','rank_score']].rename(columns={'rank_score':'positive_score'})
    neg=df[(df.label==0)&(df.same_task==1)&(df.query_mode!=df.candidate_mode)][keys+['rank_score']].rename(columns={'rank_score':'negative_score'})
    gallery=pos.merge(neg,on=keys,validate='one_to_one')
    assert len(gallery)==len(pos)==len(neg)
    gallery['outrank']=(gallery.negative_score>gallery.positive_score)+0.5*(gallery.negative_score==gallery.positive_score)
    gallery['ties']=(gallery.negative_score==gallery.positive_score).astype(int)
    task=gallery.groupby(['arm','query_task'],observed=True)[['outrank','ties']].mean().reset_index()
    ref=task[task.arm=='E'].set_index('query_task').outrank
    rng=np.random.default_rng(20261111)
    result[dataset]={}
    for arm,group in task.groupby('arm'):
        group=group.sort_values('query_task');vals=group.outrank.to_numpy(); delta=vals-ref.loc[group.query_task].to_numpy()
        idx=rng.integers(0,len(vals),(10000,len(vals)))
        result[dataset][arm]={'tasks':len(vals),'gallery_count':int((gallery.arm==arm).sum()),'outrank':float(vals.mean()),'ci95':np.quantile(vals[idx].mean(axis=1),[.025,.975]).tolist(),'delta_E':float(delta.mean()),'paired_ci95':np.quantile(delta[idx].mean(axis=1),[.025,.975]).tolist(),'ties':float(group.ties.mean())}
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({d:{k:v for k,v in vals.items() if k in ('E','B','S','T','BS','BT','ST','BST')} for d,vals in result.items()},indent=2))
