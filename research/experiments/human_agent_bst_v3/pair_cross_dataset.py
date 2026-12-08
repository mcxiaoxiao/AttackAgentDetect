#!/usr/bin/env python3
"""Task-matched pair-trained, single-trace H/A transfer (exploratory)."""
from pathlib import Path
import collections,csv,json,sys
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,confusion_matrix
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from attackagent.fingerprint_v2 import fingerprint_matrix,summarize,category_features,command_composition_profile
from attackagent.traces import ATOM_GROUP
from research.experiments.overnight_fingerprint_v1.run import load_corpus
from research.experiments.log_fingerprint_pilot_v1.run import load_runs
SEED=20261123;MIN_EVENTS=2;MAX_EVENTS=128
OUT=ROOT/'research/results/human_agent_bst_v3/cross_dataset/min2_sensitivity';OUT.mkdir(parents=True,exist_ok=True)

def dynamics(matrix):
 result=[]
 for col in range(matrix.shape[1]):
  x=matrix[:,col];x=x[np.isfinite(x)]
  if not len(x):result.extend([np.nan]*5);continue
  dif=np.diff(x)
  result.extend([np.median(x),np.percentile(x,75)-np.percentile(x,25),x[-1]-x[0] if len(x)>1 else np.nan,np.median(np.abs(dif)) if len(dif) else np.nan,np.std(dif) if len(dif) else np.nan])
 return np.asarray(result)

def extract(record,source):
 if source=='AIT':
  events=[e for e in record['events'] if e['login']][:MAX_EVENTS]; commands=[e['command'] for e in events]
  actions=[ATOM_GROUP.get(c) for c in commands]; identity=record['id']; task=record['task'];y=record['y'];group=record['source']
 else:
  commands=record['commands'][:MAX_EVENTS];actions=record['actions'][:MAX_EVENTS];identity=record['trace_id'];task=record['task_group'];y=int(record['mode']=='agent');group='unknown'
 if len(commands)<MIN_EVENTS:return None
 blocks,_=fingerprint_matrix(commands,actions=actions,timestamps=None,window=8,min_window_events=MIN_EVENTS,max_events=MAX_EVENTS)
 if blocks is None:return None
 bs=np.concatenate([summarize(blocks[k]) for k in 'BS']); dyn=np.concatenate([bs]+[dynamics(blocks[k]) for k in 'BS'])
 cats=category_features(commands,None); cat=np.r_[cats['B_cat'].ravel(),cats['S_cat'].ravel()]
 return {'id':identity,'task':task,'source':group,'y':int(y),'commands':commands,'length':len(commands),'BS':bs,'BS dynamics':dyn,'BS+categories':np.r_[bs,cat],'tool presence':command_composition_profile(commands)}

raw_cth=[r for r in load_corpus() if r['source_dataset']=='cyber-task-horizons' and r['track']=='ctf' and r['mode'] in ('human','agent')]
ct=collections.Counter((r['task_group'],r['mode']) for r in raw_cth)
tasks={r['task_group'] for r in raw_cth if ct[r['task_group'],'human'] and ct[r['task_group'],'agent']}
raw_cth=[r for r in raw_cth if r['task_group'] in tasks]; raw_ait=load_runs()
corpora={}
for name,raw in [('CTH',raw_cth),('AIT',raw_ait)]:
 corpora[name]=[row for r in raw if (row:=extract(r,name)) is not None]
 assert len({r['id'] for r in corpora[name]})==len(corpora[name])
 assert set(r['y'] for r in corpora[name])=={0,1}

def source_foldmap(rows,source):
 if source=='AIT':
  h=sorted({r['source'] for r in rows if r['y']==0});a=sorted({r['source'] for r in rows if r['y']==1})
  result={name:i%3 for i,name in enumerate(h)};result.update({name:i%3 for i,name in enumerate(a)})
  return np.array([result[r['source']] for r in rows]),result
 result={task:i%5 for i,task in enumerate(sorted({r['task'] for r in rows}))}
 return np.array([result[r['task']] for r in rows]),result

def fit_pair(rows,feat,c):
 raw=np.asarray([r[feat] for r in rows]);y=np.array([r['y'] for r in rows]);imp=SimpleImputer(strategy='median',keep_empty_features=True);x=imp.fit_transform(raw);sc=StandardScaler();x=sc.fit_transform(x)
 groups=collections.defaultdict(lambda:{0:[],1:[]})
 for i,r in enumerate(rows):groups[r['task']][r['y']].append(i)
 xx=[]; yy=[];weights=[];used=0
 for _,g in sorted(groups.items()):
  if not g[0] or not g[1]:continue
  n=len(g[0])*len(g[1]);used+=1
  for h in g[0]:
   for a in g[1]:
    diff=x[a]-x[h];xx.extend([diff,-diff]);yy.extend([1,0]);weights.extend([1/(2*n),1/(2*n)])
 assert used>=2
 # Give each task equal mass, while preserving effective sample size.
 weights=np.array(weights);weights*=len(weights)/weights.sum()
 model=LogisticRegression(C=c,fit_intercept=False,solver='liblinear',max_iter=2000,random_state=SEED);model.fit(np.array(xx),np.array(yy),sample_weight=weights)
 center=(x[y==0].mean(axis=0)+x[y==1].mean(axis=0))/2
 return imp,sc,model,center,used

def score(model,rows,feat):
 imp,sc,lr,center,_=model;v=sc.transform(imp.transform(np.asarray([r[feat] for r in rows])))-center
 return lr.predict_proba(v)[:,1]

def taskba(rows,probs):
 tasks=sorted({r['task'] for r in rows});out={}
 for task in tasks:
  idx=[i for i,r in enumerate(rows) if r['task']==task]
  if len({rows[i]['y'] for i in idx})==2:out[task]=balanced_accuracy_score([rows[i]['y'] for i in idx],(probs[idx]>=.5).astype(int))
 return out

results={};predictions=[]
for source,target in [('AIT','CTH'),('CTH','AIT')]:
 train,test=corpora[source],corpora[target];fold,foldmap=source_foldmap(train,source);candidates=[]
 for feat in ['BS','BS dynamics','BS+categories']:
  for c in [.01,.1,1]:
   oof=np.full(len(train),np.nan)
   for f in sorted(set(fold)):
    tr=[r for i,r in enumerate(train) if fold[i]!=f];idx=[i for i in range(len(train)) if fold[i]==f];te=[train[i] for i in idx];model=fit_pair(tr,feat,c);oof[idx]=score(model,te,feat)
   assert np.isfinite(oof).all()
   tb=taskba(train,oof);candidates.append({'feature':feat,'C':c,'source_grouped_task_macro_BA':float(np.mean(list(tb.values())))})
 best=max(candidates,key=lambda z:z['source_grouped_task_macro_BA']);model=fit_pair(train,best['feature'],best['C']);scores=score(model,test,best['feature']);truth=np.array([r['y'] for r in test]);prediction=(scores>=.5).astype(int);tb=taskba(test,scores);vals=np.array(list(tb.values()));rng=np.random.default_rng(SEED);ix=rng.integers(0,len(vals),(10000,len(vals)));cm=confusion_matrix(truth,prediction,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
 results[f'{source}_to_{target}']={'source_grouped_validation': 'source-group holdout' if source=='AIT' else 'task-group holdout','selection':best,'candidates':candidates,'train_tasks_with_both_modes':model[-1],'target':{'task_macro_BA':float(vals.mean()),'task_bootstrap_ci95':np.quantile(vals[ix].mean(1),[.025,.975]).tolist(),'task_count':len(vals),'pooled_BA':float(balanced_accuracy_score(truth,prediction)),'pooled_AUROC':float(roc_auc_score(truth,scores)),'human_fpr':float(fp/(tn+fp)),'agent_fnr':float(fn/(fn+tp)),'confusion_HA':cm.tolist()}}
 for r,s,p in zip(test,scores,prediction):predictions.append({'train':source,'test':target,'id':r['id'],'task':r['task'],'y':r['y'],'score':float(s),'prediction':int(p)})
(OUT/'pair_selected_metrics.json').write_text(json.dumps(results,indent=2)+'\n')
with (OUT/'pair_selected_predictions.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
print(json.dumps({k:{'selection':v['selection'],'target':v['target']} for k,v in results.items()},indent=2))
