import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

root = Path.cwd()
pred = root / 'research/results/same_mode_bst_algorithm_comparison_20261127/ait_predictions.csv.gz'
out = root / 'research/results/same_mode_bst_algorithm_comparison_20261127/ait_metrics.json'
df = pd.read_csv(pred)
assert set(df.target) == {'mode'}
assert set(df.arm) == {'E', 'BST'}
assert set(df.learner) == {'svm', 'tree', 'xgb'}
expected = (df.query_task.eq(df.candidate_task) & df.query_mode.eq(df.candidate_mode)).astype(int)
assert np.array_equal(expected.to_numpy(), df.label.to_numpy())
# Only matched four-candidate galleries enter ranking and pairwise metrics.
x = df[df.position.lt(4)].copy()
keys = ['learner', 'arm', 'fold', 'replicate', 'query_id', 'query_task']
x['gallery_fallback'] = x.groupby(keys, sort=False).fallback.transform('max').astype(bool)
x['rank_score'] = np.where(x.gallery_fallback, x.baseline_score, x.score)
x = x.sort_values(keys + ['position'], kind='stable')
assert len(x) % 4 == 0
labels = x.label.to_numpy(dtype=int).reshape(-1,4)
assert np.all(labels.sum(axis=1) == 1)
scores = x.rank_score.to_numpy(dtype=float).reshape(-1,4)
predicted = x.predicted_link.to_numpy(dtype=int).reshape(-1,4)
pos_idx = labels.argmax(axis=1)
pos = scores[np.arange(len(scores)), pos_idx]
neg = scores[labels == 0].reshape(-1,3)
greater = (neg > pos[:,None]).sum(axis=1)
ties = (neg == pos[:,None]).sum(axis=1)
gallery_auc = ((pos[:,None] > neg) + .5*(pos[:,None] == neg)).mean(axis=1)
groups = x[keys].drop_duplicates().reset_index(drop=True)
assert len(groups) == len(scores)
g = groups[['learner','arm','query_task']].copy()
g['fmr'] = predicted[labels == 0].reshape(-1,3).mean(axis=1)
g['fsr'] = 1 - predicted[labels == 1]
g['ba'] = 1 - (g.fmr + g.fsr) / 2
g['hit1'] = np.where(greater == 0, 1/(1+ties), 0.0)
g['gallery_auc'] = gallery_auc
ap=[]
for (learner,arm,task), part in x.groupby(['learner','arm','query_task'], sort=False):
    ap.append((learner,arm,task,average_precision_score(part.label.to_numpy(),part.rank_score.to_numpy())))
ap=pd.DataFrame(ap,columns=['learner','arm','query_task','pair_ap'])
task=g.groupby(['learner','arm','query_task'], sort=False)[['ba','hit1','fmr','fsr','gallery_auc']].mean().join(ap.set_index(['learner','arm','query_task']))
metrics=['ba','hit1','fmr','fsr','gallery_auc','pair_ap']
rng=np.random.default_rng(20261118)
results={'dataset':'AIT','target':'same task and same recorded mode','tasks':12,'runs':109,'repetitions':100,'learners':{},'bootstrap':{'unit':'task','draws':10000,'seed':20261118}}
for learner in ['svm','tree','xgb']:
    a=task.xs(learner,level='learner')
    base=a.xs('E',level='arm').sort_index()
    profile=a.xs('BST',level='arm').sort_index()
    assert base.index.equals(profile.index)
    delta=profile[metrics]-base[metrics]
    idx=rng.integers(0,len(base),size=(10000,len(base)))
    ci=np.quantile(delta.to_numpy()[idx].mean(axis=1),[.025,.975],axis=0)
    results['learners'][learner]={arm:{metric:float(frame[metric].mean()) for metric in metrics} for arm,frame in [('E',base),('BST',profile)]}
    results['learners'][learner]['BST_delta_vs_E']={metric:{'estimate':float(delta[metric].mean()),'ci95':[float(ci[0,i]),float(ci[1,i])]} for i,metric in enumerate(metrics)}
out.write_text(json.dumps(results,indent=2)+'\n')
for learner, vals in results['learners'].items():
    print(learner)
    for arm in ['E','BST']:
        v=vals[arm]
        print(arm, ' '.join(f'{m}={100*v[m]:.2f}' for m in ['ba','hit1','fmr','fsr']))
    print('delta', ' '.join(f'{m}={100*vals["BST_delta_vs_E"][m]["estimate"]:+.2f}[{100*vals["BST_delta_vs_E"][m]["ci95"][0]:+.2f},{100*vals["BST_delta_vs_E"][m]["ci95"][1]:+.2f}]' for m in ['ba','hit1','fmr','fsr']))
