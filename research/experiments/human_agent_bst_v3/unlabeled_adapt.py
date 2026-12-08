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


from sklearn.ensemble import ExtraTreesClassifier

def fit_predict(train,test,feat,kind,param):
 x=np.asarray([r[feat] for r in train]);z=np.asarray([r[feat] for r in test]);y=np.asarray([r['y'] for r in train]);imp=SimpleImputer(strategy='median',keep_empty_features=True);x=imp.fit_transform(x);z=imp.transform(z)
 # Unsupervised batch adaptation: fit target scaler on target feature values only.
 x=StandardScaler().fit_transform(x);z=StandardScaler().fit_transform(z)
 if kind=='logistic':model=LogisticRegression(C=param,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=SEED)
 else:model=ExtraTreesClassifier(n_estimators=300,max_depth=param,min_samples_leaf=3,class_weight='balanced',n_jobs=1,random_state=SEED)
 model.fit(x,y);return model.predict_proba(z)[:,1]

def taskba(rows,probs):
 values={}
 for t in sorted({r['task'] for r in rows}):
  idx=[i for i,r in enumerate(rows) if r['task']==t]
  if len({rows[i]['y'] for i in idx})==2:values[t]=balanced_accuracy_score([rows[i]['y'] for i in idx],(probs[idx]>=.5).astype(int))
 return values

def makefold(rows,source):
 if source=='AIT':
  h=sorted({r['source'] for r in rows if r['y']==0});a=sorted({r['source'] for r in rows if r['y']==1});m={v:i%3 for i,v in enumerate(h)};m.update({v:i%3 for i,v in enumerate(a)});return np.array([m[r['source']] for r in rows])
 m={v:i%5 for i,v in enumerate(sorted({r['task'] for r in rows}))};return np.array([m[r['task']] for r in rows])

results={};predictions=[]
for source,target in [('AIT','CTH'),('CTH','AIT')]:
 train,test=corpora[source],corpora[target];fold=makefold(train,source);candidates=[]
 for feat in ['BS','BS dynamics','BS+categories']:
  for kind,param in [('logistic',.01),('logistic',.1),('logistic',1),('trees',3),('trees',5)]:
   oof=np.full(len(train),np.nan)
   for f in sorted(set(fold)):
    tr=[r for i,r in enumerate(train) if fold[i]!=f];idx=[i for i in range(len(train)) if fold[i]==f];te=[train[i] for i in idx];oof[idx]=fit_predict(tr,te,feat,kind,param)
   assert np.isfinite(oof).all();values=taskba(train,oof);candidates.append({'feature':feat,'classifier':kind,'parameter':param,'source_grouped_validation_BA':float(np.mean(list(values.values())))})
 best=max(candidates,key=lambda v:v['source_grouped_validation_BA']);s=fit_predict(train,test,best['feature'],best['classifier'],best['parameter']);y=np.array([r['y'] for r in test]);p=(s>=.5).astype(int);values=np.array(list(taskba(test,s).values()));idx=np.random.default_rng(SEED).integers(0,len(values),(10000,len(values)));cm=confusion_matrix(y,p,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
 results[f'{source}_to_{target}']={'selection':best,'candidates':candidates,'target':{'task_macro_BA':float(values.mean()),'task_bootstrap_ci95':np.quantile(values[idx].mean(1),[.025,.975]).tolist(),'task_count':len(values),'pooled_AUROC':float(roc_auc_score(y,s)),'human_fpr':float(fp/(tn+fp)),'agent_fnr':float(fn/(fn+tp)),'confusion_HA':cm.tolist()}}
 for r,sc,cl in zip(test,s,p):predictions.append({'train':source,'test':target,'id':r['id'],'task':r['task'],'y':r['y'],'score':float(sc),'prediction':int(cl)})
(OUT/'unlabeled_adapt_metrics.json').write_text(json.dumps(results,indent=2)+'\n')
with (OUT/'unlabeled_adapt_predictions.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
print(json.dumps({k:{'selection':v['selection'],'target':v['target']} for k,v in results.items()},indent=2))
