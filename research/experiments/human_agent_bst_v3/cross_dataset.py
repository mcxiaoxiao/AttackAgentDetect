#!/usr/bin/env python3
"""Fixed bidirectional AIT/CTH BS H/A transfer; see cross_dataset_protocol.md."""
from pathlib import Path
import argparse,collections,csv,hashlib,json,sys,warnings
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from attackagent.fingerprint_v2 import fingerprint_matrix,summarize,category_features,command_composition_profile
from attackagent.traces import ATOM_GROUP
from research.experiments.overnight_fingerprint_v1.run import load_corpus
from research.experiments.log_fingerprint_pilot_v1.run import load_runs
from research.experiments.bst_dimension_selection.paper_config import (
    LEGACY_IDS, SCALAR_BS_LEGACY_IDS, SIGNATURE_LEGACY_IDS,
    PAPER_OUT, output_path, selected_blocks,
)
parser=argparse.ArgumentParser()
parser.add_argument('--min-events',type=int,choices=[2,4],default=4)
args=parser.parse_args()
OUT=output_path(ROOT/'research/results/human_agent_bst_v3/cross_dataset', 'cross_dataset')
if args.min_events==2: OUT=OUT/'min2_sensitivity'
OUT.mkdir(parents=True,exist_ok=True)
SEED=20261123;MIN_EVENTS=args.min_events;MAX_EVENTS=128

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
 if PAPER_OUT:blocks=selected_blocks(blocks, 'BS')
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
features=['BS','BS dynamics','BS+categories','tool presence','command TF-IDF','log length']
all_predictions=[];results={}; rng=np.random.default_rng(SEED)
for source,target in [('AIT','CTH'),('CTH','AIT')]:
 train,test=corpora[source],corpora[target]; y=np.array([r['y'] for r in train]);truth=np.array([r['y'] for r in test]);task_names=sorted({r['task'] for r in test});key=f'{source}_to_{target}';results[key]={}
 for method in features:
  if method=='command TF-IDF':
   vec=TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b[\w.+-]+\b',sublinear_tf=True)
   x=vec.fit_transform([' '.join(r['commands']) for r in train]);z=vec.transform([' '.join(r['commands']) for r in test]);model=LogisticRegression(C=1,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=SEED)
  else:
   x=np.asarray([[np.log1p(r['length'])] for r in train]) if method=='log length' else np.asarray([r[method] for r in train]);z=np.asarray([[np.log1p(r['length'])] for r in test]) if method=='log length' else np.asarray([r[method] for r in test]);steps=[SimpleImputer(strategy='median',keep_empty_features=True)]
   if method!='tool presence': steps.append(StandardScaler())
   steps.append(LogisticRegression(C=.1 if method=='tool presence' else 1,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=SEED));model=make_pipeline(*steps)
  model.fit(x,y);score=model.predict_proba(z)[:,1];pred=(score>=.5).astype(int);task_scores=[]
  for task in task_names:
   idx=[i for i,r in enumerate(test) if r['task']==task]
   if len(set(truth[idx]))==2:task_scores.append(float(balanced_accuracy_score(truth[idx],pred[idx])))
  index=rng.integers(0,len(task_scores),(10000,len(task_scores)))
  cm=confusion_matrix(truth,pred,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
  results[key][method]={'task_macro_BA':float(np.mean(task_scores)),'task_bootstrap_95CI':np.quantile(np.asarray(task_scores)[index].mean(axis=1),[.025,.975]).tolist(),'both_role_tasks':len(task_scores),'total_tasks':len(task_names),'pooled_BA':float(balanced_accuracy_score(truth,pred)),'pooled_AUROC':float(roc_auc_score(truth,score)),'human_fpr':float(fp/(tn+fp)),'agent_fnr':float(fn/(fn+tp)),'confusion_HA':cm.tolist()}
  for r,s,p in zip(test,score,pred):all_predictions.append({'train':source,'test':target,'method':method,'id':r['id'],'task':r['task'],'source_group':r['source'],'y':r['y'],'score':float(s),'prediction':int(p)})
with (OUT/'predictions.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(all_predictions[0]));w.writeheader();w.writerows(all_predictions)
manifest={'protocol':'fixed bidirectional cross-dataset; previously inspected datasets, exploratory','event_filter':'existing source view; no shell initialization filtering','features':'uniform command/action events; timing unavailable in both transfer directions','threshold':0.5,'min_window_events':MIN_EVENTS,'corpora':{name:{'n':len(rows),'human':sum(r['y']==0 for r in rows),'agent':sum(r['y']==1 for r in rows),'tasks':len({r['task'] for r in rows}),'events_min':min(r['length'] for r in rows),'events_max':max(r['length'] for r in rows)} for name,rows in corpora.items()},'raw_counts':{'CTH_both_role_tasks':len(raw_cth),'AIT':len(raw_ait)},'metrics':results}
if PAPER_OUT:
 manifest['selected_window_measurements']=SCALAR_BS_LEGACY_IDS
 manifest['selected_pairwise_signature_measurements']=SIGNATURE_LEGACY_IDS
(OUT/'metrics.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))

# Follow-up: choose the representation and classifier entirely inside source.
from sklearn.ensemble import ExtraTreesClassifier

def estimator(method,kind,param):
 steps=[SimpleImputer(strategy='median',keep_empty_features=True)]
 if kind=='logistic':
  steps.extend([StandardScaler(),LogisticRegression(C=param,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=SEED)])
 else:
  steps.append(ExtraTreesClassifier(n_estimators=300,max_depth=param,min_samples_leaf=3,class_weight='balanced',n_jobs=1,random_state=SEED))
 return make_pipeline(*steps)

selection={}; selected_preds=[]
for source,target in [('AIT','CTH'),('CTH','AIT')]:
 train,test=corpora[source],corpora[target]; yy=np.array([r['y'] for r in train]);truth=np.array([r['y'] for r in test])
 if source=='AIT':
  h=sorted({r['source'] for r in train if r['y']==0});a=sorted({r['source'] for r in train if r['y']==1})
  foldmap={name:i%3 for i,name in enumerate(h)};foldmap.update({name:i%3 for i,name in enumerate(a)})
  fold=np.array([foldmap[r['source']] for r in train])
 else:
  foldmap={task:i%5 for i,task in enumerate(sorted({r['task'] for r in train}))};fold=np.array([foldmap[r['task']] for r in train])
 candidates=[]
 for feature in ['BS','BS dynamics','BS+categories']:
  x=np.asarray([r[feature] for r in train])
  for kind,param in [('logistic',.01),('logistic',.1),('logistic',1),('trees',3),('trees',5)]:
   preds=np.full(len(train),-1,int)
   for f in sorted(set(fold)):
    fit=fold!=f;hold=~fit;model=estimator(feature,kind,param);model.fit(x[fit],yy[fit]);preds[hold]=(model.predict_proba(x[hold])[:,1]>=.5).astype(int)
   scores=[]
   for task in sorted({r['task'] for r in train}):
    idx=[i for i,r in enumerate(train) if r['task']==task]
    if len(set(yy[idx]))==2:scores.append(balanced_accuracy_score(yy[idx],preds[idx]))
   candidates.append({'feature':feature,'kind':kind,'parameter':param,'source_grouped_task_macro_BA':float(np.mean(scores))})
 best=max(candidates,key=lambda c:c['source_grouped_task_macro_BA']);feat=best['feature'];model=estimator(feat,best['kind'],best['parameter']);model.fit(np.array([r[feat] for r in train]),yy)
 score=model.predict_proba(np.array([r[feat] for r in test]))[:,1];pred=(score>=.5).astype(int);scores=[]
 for task in sorted({r['task'] for r in test}):
  idx=[i for i,r in enumerate(test) if r['task']==task]
  if len(set(truth[idx]))==2:scores.append(balanced_accuracy_score(truth[idx],pred[idx]))
 ix=np.random.default_rng(SEED).integers(0,len(scores),(10000,len(scores)));cm=confusion_matrix(truth,pred,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
 selection[f'{source}_to_{target}']={'inner_protocol':'source-group holdout' if source=='AIT' else 'task-group holdout','inner_fold_map':foldmap,'candidates':candidates,'selected':best,'target':{'task_macro_BA':float(np.mean(scores)),'task_bootstrap_95CI':np.quantile(np.array(scores)[ix].mean(axis=1),[.025,.975]).tolist(),'both_role_tasks':len(scores),'pooled_BA':float(balanced_accuracy_score(truth,pred)),'pooled_AUROC':float(roc_auc_score(truth,score)),'human_fpr':float(fp/(tn+fp)),'agent_fnr':float(fn/(fn+tp)),'confusion_HA':cm.tolist()}}
 for r,s,p in zip(test,score,pred):selected_preds.append({'train':source,'test':target,'id':r['id'],'task':r['task'],'y':r['y'],'score':float(s),'prediction':int(p)})
(OUT/'source_selected_metrics.json').write_text(json.dumps(selection,indent=2)+'\n')
with (OUT/'source_selected_predictions.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(selected_preds[0]));w.writeheader();w.writerows(selected_preds)
print(json.dumps({key:{'selected':value['selected'],'target':value['target']} for key,value in selection.items()},indent=2))

# Additional development diagnostic: threshold chosen solely on source OOF scores.
threshold_results={};threshold_predictions=[]
for source,target in [('AIT','CTH'),('CTH','AIT')]:
 train,test=corpora[source],corpora[target]; y=np.array([r['y'] for r in train]);truth=np.array([r['y'] for r in test]);data=selection[f'{source}_to_{target}'];best=data['selected'];feat=best['feature'];mapping=data['inner_fold_map'];fold=np.array([mapping[r['source'] if source=='AIT' else r['task']] for r in train]);x=np.array([r[feat] for r in train]);oof=np.full(len(train),np.nan)
 for f in sorted(set(fold)):
  fit=fold!=f;hold=~fit;model=estimator(feat,best['kind'],best['parameter']);model.fit(x[fit],y[fit]);oof[hold]=model.predict_proba(x[hold])[:,1]
 assert np.isfinite(oof).all()
 def macro(records,truth,pred):
  values=[]
  for task in sorted({r['task'] for r in records}):
   idx=[i for i,r in enumerate(records) if r['task']==task]
   if len(set(truth[idx]))==2:values.append(balanced_accuracy_score(truth[idx],pred[idx]))
  return float(np.mean(values)),values
 grid=np.arange(1,20)/20
 threshold=max(grid,key=lambda v:(macro(train,y,(oof>=v).astype(int))[0],-abs(v-.5),-v))
 model=estimator(feat,best['kind'],best['parameter']);model.fit(x,y);scores=model.predict_proba(np.array([r[feat] for r in test]))[:,1];pred=(scores>=threshold).astype(int);ba,task_scores=macro(test,truth,pred);rng=np.random.default_rng(SEED);idx=rng.integers(0,len(task_scores),(10000,len(task_scores)));cm=confusion_matrix(truth,pred,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
 threshold_results[f'{source}_to_{target}']={'selected_feature':best,'threshold_selected_on_source_oof':float(threshold),'source_oof_BA_at_chosen_threshold':macro(train,y,(oof>=threshold).astype(int))[0],'target_task_macro_BA':ba,'target_task_bootstrap_ci95':np.quantile(np.asarray(task_scores)[idx].mean(axis=1),[.025,.975]).tolist(),'pooled_AUROC':float(roc_auc_score(truth,scores)),'human_fpr':float(fp/(tn+fp)),'agent_fnr':float(fn/(fn+tp)),'confusion_HA':cm.tolist()}
 for r,s,p in zip(test,scores,pred):threshold_predictions.append({'train':source,'test':target,'id':r['id'],'task':r['task'],'y':r['y'],'score':float(s),'threshold':float(threshold),'prediction':int(p)})
(OUT/'source_threshold_metrics.json').write_text(json.dumps(threshold_results,indent=2)+'\n')
with (OUT/'source_threshold_predictions.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(threshold_predictions[0]));w.writeheader();w.writerows(threshold_predictions)
print(json.dumps(threshold_results,indent=2))
