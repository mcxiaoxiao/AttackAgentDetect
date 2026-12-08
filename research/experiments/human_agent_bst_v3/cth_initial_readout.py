#!/usr/bin/env python3
"""Exploratory CTH task-held-out H/A readout; no model/actor holdout claim.

CTH CTF tasks with both released roles; fixed five grouped folds. Every
transformation and vocabulary is fitted on outer-training tasks. Each run has
one OOF prediction per arm. No event removal or timing imputation is used.
"""
from pathlib import Path
import collections,csv,hashlib,json,sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from attackagent.fingerprint_v2 import fingerprint_matrix, summarize, category_features, combine_category_summary, command_composition_profile
from research.experiments.overnight_fingerprint_v1.run import load_corpus
OUT=ROOT/'research/results/human_agent_bst_v3';OUT.mkdir(parents=True,exist_ok=True)
raw=[r for r in load_corpus() if r['source_dataset']=='cyber-task-horizons' and r['track']=='ctf']
counts=collections.Counter((r['task_group'],r['mode']) for r in raw)
tasks=sorted({r['task_group'] for r in raw if counts[r['task_group'],'human'] and counts[r['task_group'],'agent']})
rows=[]
for r in raw:
 if r['task_group'] not in tasks or r['mode'] not in ('human','agent'): continue
 cmds=r['commands'][:128];acts=r['actions'][:128]
 blocks,_=fingerprint_matrix(cmds,actions=acts,window=8,min_window_events=2,max_events=128)
 if blocks is None: continue
 cats=category_features(cmds,None)
 cat=combine_category_summary(cats)
 bs=np.r_[summarize(blocks['B']),summarize(blocks['S'])]
 rows.append({'id':r['trace_id'],'task':r['task_group'],'y':int(r['mode']=='agent'),'commands':cmds,'bs':bs,'bs_cat':np.r_[bs,cat], 'tools':command_composition_profile(cmds)})
assert len({r['id'] for r in rows})==len(rows)
fold={task:i%5 for i,task in enumerate(tasks)}
y=np.array([r['y'] for r in rows]);pred=[]
for arm in ['BS','BS+category','tool presence','command TF-IDF']:
 for f in range(5):
  train=np.array([i for i,r in enumerate(rows) if fold[r['task']]!=f]);test=np.array([i for i,r in enumerate(rows) if fold[r['task']]==f])
  if arm=='command TF-IDF':
   vec=TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b[\w.+-]+\b',sublinear_tf=True)
   x=vec.fit_transform([' '.join(rows[i]['commands']) or 'EMPTYTOKEN' for i in train]); z=vec.transform([' '.join(rows[i]['commands']) or 'EMPTYTOKEN' for i in test]);model=LogisticRegression(C=1,class_weight='balanced',solver='liblinear',random_state=20261123)
  else:
   key={'BS':'bs','BS+category':'bs_cat','tool presence':'tools'}[arm];x=np.array([rows[i][key] for i in train]);z=np.array([rows[i][key] for i in test]);steps=[SimpleImputer(strategy='median',keep_empty_features=True)]
   if arm!='tool presence':steps.append(StandardScaler())
   steps.append(LogisticRegression(C=.1 if arm=='tool presence' else 1,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=20261123));model=make_pipeline(*steps)
  model.fit(x,y[train]);scores=model.predict_proba(z)[:,1]
  for i,score in zip(test,scores):pred.append({'arm':arm,'fold':f,'id':rows[i]['id'],'task':rows[i]['task'],'label':int(y[i]),'score':float(score),'prediction':int(score>=.5)})
with (OUT/'cth_initial_predictions.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(pred[0]));w.writeheader();w.writerows(pred)
result={};rng=np.random.default_rng(20261123)
for arm in ['BS','BS+category','tool presence','command TF-IDF']:
 part=[p for p in pred if p['arm']==arm]; yy=np.array([p['label'] for p in part]);sc=np.array([p['score'] for p in part]); pp=np.array([p['prediction'] for p in part]);bs=[]
 for t in tasks:
  subset=[p for p in part if p['task']==t]
  if len({p['label'] for p in subset})==2:bs.append(balanced_accuracy_score([p['label'] for p in subset],[p['prediction'] for p in subset]))
 idx=rng.integers(0,len(bs),(10000,len(bs)))
 result[arm]={'task_macro_BA':float(np.mean(bs)),'task_bootstrap_CI95':[float(z) for z in np.quantile(np.array(bs)[idx].mean(axis=1),[.025,.975])],'pooled_AUROC':float(roc_auc_score(yy,sc))}
manifest={'dataset':'CTH CTF both-role task cohort; exploratory','timing':'not available, BS only','protocol':'task grouped five-fold, fixed 0.5, task-macro BA, pooled AUROC','n':len(rows),'human':int((y==0).sum()),'agent':int((y==1).sum()),'tasks_total':len(tasks),'task_folds':fold,'task_support_after_filter':len(bs),'max_events':128,'min_window_events':2,'event_filter':'no startup removal; existing normalized corpus','source_holdout':'not evaluated: human actor identities not established in normalized data','source_file_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'research/results/behavior_corpus_v1/trace_registry.csv',ROOT/'research/results/behavior_corpus_v1/evidence.jsonl']},'metrics':result}
(OUT/'cth_initial_metrics.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
