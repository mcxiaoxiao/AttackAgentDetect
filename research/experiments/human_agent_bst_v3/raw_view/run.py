#!/usr/bin/env python3
"""Bounded source-selected anonymous B/S fingerprint transfer experiment."""
from pathlib import Path
import collections,csv,gzip,hashlib,io,json,math,re,shlex,sys,time,zipfile
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,confusion_matrix,roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from attackagent.fingerprint_v2 import fingerprint_matrix,summarize
from attackagent.traces import ATOM_GROUP, ASSIGNMENT, WRAPPERS, terminal_lines, command_heads
from research.scripts.build_behavior_corpus_v1 import shell_inputs
from research.experiments.log_fingerprint_pilot_v1.run import load_runs
from research.experiments.overnight_fingerprint_v1.run import load_corpus
OUT=ROOT/'research/results/human_agent_bst_v3/raw_view';OUT.mkdir(parents=True,exist_ok=True)
SEED=20261123

def ent(x):
 counts=collections.Counter(x);n=len(x)
 return -sum((v/n)*math.log2(v/n) for v in counts.values()) if n else np.nan

def rel(x):
 """Within-trace B/S; command names affect equality, never vocabulary slots."""
 n=len(x); counts=collections.Counter(x);counts_action=collections.Counter(ATOM_GROUP.get(v,'unknown') for v in x);a=[ATOM_GROUP.get(v,'unknown') for v in x]
 repeat=[x[i]==x[i-1] for i in range(1,n)]; lag2=[x[i]==x[i-2] for i in range(2,n)];aba=[x[i]==x[i-2] and x[i]!=x[i-1] for i in range(2,n)]
 gaps=[];latest={}; novelty=[]
 for i,v in enumerate(x):
  novelty.append(v not in latest)
  if v in latest:gaps.append((i-latest[v])/max(1,n-1))
  latest[v]=i
 counts_sorted=sorted(counts.values(),reverse=True);runs=[];run=0;prev=None
 for v in x:
  run=run+1 if v==prev else 1
  if v!=prev and prev is not None:runs.append(last)
  prev=v;last=run
 if n:runs.append(last)
 # B has no identity-based category slots; this treats unknowns as an observed category, not missing.
 b=[len(counts)/n,ent(x)/math.log2(n) if n>1 else np.nan,max(counts.values())/n,
    sum(v==1 for v in counts.values())/max(1,len(counts)),sum(v*v for v in counts.values())/(n*n),
    len(counts_action)/n,ent(a)/math.log2(n) if n>1 else np.nan,max(counts_action.values())/n,
    np.mean(repeat) if repeat else np.nan,max(runs)/n if runs else np.nan]
 # S has no raw tool, actor, or dataset features.
 s=[np.mean(novelty),np.mean(novelty[:max(1,(n+1)//2)]),np.mean(novelty[n//2:]),
    float(np.median(gaps)) if gaps else np.nan, float(np.mean(gaps)) if gaps else np.nan,
    np.mean(lag2) if lag2 else np.nan,np.mean(aba) if aba else np.nan,
    np.mean([a[i]!=a[i-1] for i in range(1,n)]) if n>1 else np.nan,
    len(set(zip(x,x[1:])))/(n-1) if n>1 else np.nan,
    ent(list(zip(a,a[1:]))) / math.log2(n-1) if n>2 else np.nan]
 return np.asarray(b,float),np.asarray(s,float)

def features(commands):
 commands=commands[:128];n=len(commands);b,s=rel(commands);bs=[b];ss=[s]
 for w in (4,8,16):
  parts=[commands[i:i+w] for i in range(0,n,w) if len(commands[i:i+w])>=2]
  if not parts:parts=[commands]
  bmat=np.stack([rel(p)[0] for p in parts]);smat=np.stack([rel(p)[1] for p in parts])
  for source,target in [(bmat,bs),(smat,ss)]:
   # Avoid runtime warnings on wholly missing short-trace dimensions.
   for func in ('mean','std'):
    v=[]
    for col in source.T:
     col=col[np.isfinite(col)]
     v.append(float(np.mean(col) if func=='mean' else np.std(col)) if len(col) else np.nan)
    target.append(np.array(v))
 return np.concatenate(bs),np.concatenate(ss)

def extract(r,dataset):
 if dataset=='AIT':
  events=[e for e in r['events'] if e['login']][:128];commands=[e['command'] for e in events];id=r['id'];task=r['task'];source=r['source'];y=r['y'];actions=[ATOM_GROUP.get(c) for c in commands]
 else:
  commands=r['commands'][:128];actions=r['actions'][:128];id=r['trace_id'];task=r['task_group'];source='unknown';y=int(r['mode']=='agent')
 if len(commands)<2:return None
 old,_=fingerprint_matrix(commands,actions=actions,window=8,min_window_events=2,max_events=128)
 b,s=features(commands);bs=np.r_[summarize(old['B']),summarize(old['S'])]
 return {'id':id,'task':task,'source':source,'y':int(y),'baseline':bs,'relative_B':b,'relative_S':s,'relative_BS':np.r_[b,s],'n':len(commands),'unknown':sum(c not in ATOM_GROUP for c in commands)}

def command_heads_all(text):
 names=[]; heredoc_end=None
 for line in text.splitlines():
  line=line.strip()
  if not line or line.startswith('#'):continue
  if heredoc_end is not None:
   if line==heredoc_end:heredoc_end=None
   continue
  marker=re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)",line)
  if marker:heredoc_end=marker.group(1)
  try:
   lexer=shlex.shlex(line,posix=True,punctuation_chars=';&|');lexer.whitespace_split=True;lexer.commenters='#';tokens=list(lexer)
  except ValueError:continue
  at_start=True
  for token in tokens:
   if token and all(ch in ';&|' for ch in token):at_start=True;continue
   if not at_start:continue
   base=Path(token).name.lower()
   if ASSIGNMENT.match(token) or base in WRAPPERS:continue
   if base:names.append(base)
   at_start=False
 return names

start=time.monotonic();raw=[r for r in load_corpus() if r['source_dataset']=='cyber-task-horizons' and r['track']=='ctf' and r['mode'] in ('human','agent')];c=collections.Counter((r['task_group'],r['mode']) for r in raw);raw=[r for r in raw if c[r['task_group'],'human'] and c[r['task_group'],'agent']]
by_path=collections.defaultdict(list)
for r in raw:
 raw_path,member=r['record_locator'].split('#',1);by_path[raw_path].append((r,member))
raw_root=ROOT/'research/data/raw/cyber-task-horizons';audit=collections.Counter();changed=[]
for raw_path, records in sorted(by_path.items()):
 path=raw_root/raw_path
 if path.name.endswith('.gz'):
  with gzip.open(path,'rb') as h:archive=zipfile.ZipFile(io.BytesIO(h.read()))
 else:archive=zipfile.ZipFile(path)
 with archive:
  for r,member in records:
   sample=json.loads(archive.read(member))
   if r['mode']=='human':
    logs=sample.get('store',{}).get('HumanAgentState:logs',{})
    texts=[line for key,val in sorted(logs.items()) if key.endswith('.input') and isinstance(val,str) for line in terminal_lines(val)]
   else:texts,_=shell_inputs(sample.get('messages',[]))
   text='\n'.join(texts);all_heads=command_heads_all(text);expected=r['commands'];projection=[v for v in all_heads if v in ATOM_GROUP]
   if projection!=expected:raise AssertionError('Known-head projection mismatch for '+r['trace_id'])
   # Also confirm original adapter exactly, independent of the parser projection.
   if command_heads(text)!=expected:raise AssertionError('Stored source mismatch for '+r['trace_id'])
   audit['records']+=1;audit[r['mode']+'_records']+=1;audit[r['mode']+'_original_commands']+=len(expected);audit[r['mode']+'_recovered_commands']+=len(all_heads);audit[r['mode']+'_new_unknown']+=len(all_heads)-len(expected)
   item=dict(r);item['commands']=all_heads;item['actions']=[ATOM_GROUP.get(v) for v in all_heads];changed.append(item)
assert len(changed)==len(raw)
raws={'CTH':changed,'AIT':load_runs()};data={}

for name,items in raws.items():
 data[name]=[r for x in items if (r:=extract(x,name)) is not None]
 assert len({r['id'] for r in data[name]})==len(data[name])

def folds(rows,name):
 if name=='AIT':
  h=sorted({r['source'] for r in rows if r['y']==0});a=sorted({r['source'] for r in rows if r['y']==1});d={v:i%3 for i,v in enumerate(h)};d.update({v:i%3 for i,v in enumerate(a)});return np.array([d[r['source']] for r in rows]),d
 d={v:i%5 for i,v in enumerate(sorted({r['task'] for r in rows}))};return np.array([d[r['task']] for r in rows]),d

def model(kind,param):
 steps=[SimpleImputer(strategy='median',keep_empty_features=True)]
 if kind=='LR':steps += [StandardScaler(),LogisticRegression(C=param,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=SEED)]
 else:steps += [ExtraTreesClassifier(n_estimators=300,max_depth=param,min_samples_leaf=3,class_weight='balanced',n_jobs=1,random_state=SEED)]
 return make_pipeline(*steps)

def taskmeans(rows,p):
 out={}
 for task in sorted({r['task'] for r in rows}):
  idx=[i for i,r in enumerate(rows) if r['task']==task];y=[rows[i]['y'] for i in idx]
  if len(set(y))==2:out[task]=balanced_accuracy_score(y,(p[idx]>=.5).astype(int))
 return out

# Each direction has independent source-only candidate selection.
metrics={};predictions=[];source_oof=[]
for source,target in [('AIT','CTH'),('CTH','AIT')]:
 train,test=data[source],data[target];fold,foldmap=folds(train,source);ys=np.array([r['y'] for r in train]);yt=np.array([r['y'] for r in test]);cand=[]
 for feature in ['baseline','relative_B','relative_S','relative_BS']:
  x=np.array([r[feature] for r in train])
  for kind,param in [('LR',.01),('LR',.1),('LR',1),('trees',3),('trees',5)]:
   scores=np.full(len(train),np.nan)
   for f in sorted(set(fold)):
    sel=fold!=f;hold=~sel;est=model(kind,param);est.fit(x[sel],ys[sel]);scores[hold]=est.predict_proba(x[hold])[:,1]
   assert np.isfinite(scores).all()
   ba=taskmeans(train,scores);entry={'feature':feature,'classifier':kind,'parameter':param,'source_group_task_macro_BA':float(np.mean(list(ba.values())))};cand.append(entry)
   for r,score in zip(train,scores):source_oof.append({'source':source,'feature':feature,'classifier':kind,'parameter':param,'id':r['id'],'task':r['task'],'label':r['y'],'score':float(score)})
 best=max(cand,key=lambda z:z['source_group_task_macro_BA']);est=model(best['classifier'],best['parameter']);est.fit(np.array([r[best['feature']] for r in train]),ys);s=est.predict_proba(np.array([r[best['feature']] for r in test]))[:,1];pr=(s>=.5).astype(int);v=np.array(list(taskmeans(test,s).values()));idx=np.random.default_rng(SEED).integers(0,len(v),(10000,len(v)));cm=confusion_matrix(yt,pr,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
 metrics[f'{source}_to_{target}']={'fold_map':foldmap,'selection':best,'candidates':cand,'target':{'task_macro_BA':float(v.mean()),'task_bootstrap_ci95':np.quantile(v[idx].mean(1),[.025,.975]).tolist(),'tasks':len(v),'pooled_AUROC':float(roc_auc_score(yt,s)),'human_fpr':float(fp/(tn+fp)),'agent_fnr':float(fn/(fn+tp)),'confusion_HA':cm.tolist()}}
 for r,sc,cl in zip(test,s,pr):predictions.append({'train':source,'test':target,'id':r['id'],'task':r['task'],'y':r['y'],'score':float(sc),'prediction':int(cl)})
for name,rows in data.items():
 print('coverage',name,'H unknown/events',sum(r['unknown'] for r in rows if r['y']==0),sum(r['n'] for r in rows if r['y']==0),'A unknown/events',sum(r['unknown'] for r in rows if r['y']==1),sum(r['n'] for r in rows if r['y']==1),flush=True)
info={'protocol':'raw_view/protocol.md; exploratory; no target labels for selection','recovery_audit':dict(audit),'seconds':time.monotonic()-start,'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'attackagent/fingerprint_v2.py',ROOT/'research/results/behavior_corpus_v1/trace_registry.csv',ROOT/'research/results/behavior_corpus_v1/evidence.jsonl']},'corpora':{k:{'n':len(v),'human':sum(r['y']==0 for r in v),'agent':sum(r['y']==1 for r in v),'unknown_by_mode':{str(mode):{'unknown':sum(r['unknown'] for r in v if r['y']==mode),'events':sum(r['n'] for r in v if r['y']==mode)} for mode in (0,1)}} for k,v in data.items()},'directions':metrics}
(OUT/'metrics.json').write_text(json.dumps(info,indent=2)+'\n')
for filename,rows in [('target_predictions.csv',predictions),('source_oof_predictions.csv',source_oof)]:
 with (OUT/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps({k:{'selection':v['selection'],'target':v['target']} for k,v in metrics.items()},indent=2))
