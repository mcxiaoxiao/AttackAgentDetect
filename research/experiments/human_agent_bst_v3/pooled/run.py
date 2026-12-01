#!/usr/bin/env python3
"""Pooled H/A nested task-group validation; see protocol.md."""
from pathlib import Path
import collections,csv,gzip,hashlib,io,json,math,re,shlex,sys,time,zipfile
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,confusion_matrix,roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from attackagent.fingerprint_v2 import fingerprint_matrix,summarize as fingerprint_summarize,command_composition_profile
from attackagent.traces import ATOM_GROUP, ASSIGNMENT, WRAPPERS, terminal_lines, command_heads
from research.scripts.build_behavior_corpus_v1 import shell_inputs
from research.experiments.log_fingerprint_pilot_v1.run import load_runs
from research.experiments.overnight_fingerprint_v1.run import load_corpus
from research.experiments.bst_dimension_selection.paper_config import (
    LEGACY_IDS, SCALAR_LEGACY_IDS, SIGNATURE_LEGACY_IDS,
    PAPER_OUT, output_path, selected_blocks,
)
OUT=output_path(ROOT/'research/results/human_agent_bst_v3/pooled', 'pooled');OUT.mkdir(parents=True,exist_ok=True)
SEED=20261123

def ent(x):
 counts=collections.Counter(x);n=len(x)
 return -sum((v/n)*math.log2(v/n) for v in counts.values()) if n else np.nan

def rel(x):
 """Within-trace B/S; command names affect equality, never vocabulary slots."""
 n=len(x); counts=collections.Counter(x);a=[ATOM_GROUP.get(v) for v in x];known=[v for v in a if v is not None];counts_action=collections.Counter(known);n_known=len(known)
 repeat=[x[i]==x[i-1] for i in range(1,n)]; lag2=[x[i]==x[i-2] for i in range(2,n)];aba=[x[i]==x[i-2] and x[i]!=x[i-1] for i in range(2,n)]
 gaps=[];latest={}; novelty=[]
 for i,v in enumerate(x):
  novelty.append(v not in latest)
  if v in latest:gaps.append((i-latest[v])/max(1,n-1))
  latest[v]=i
 runs=[];run=0;prev=None
 for v in x:
  run=run+1 if v==prev else 1
  if v!=prev and prev is not None:runs.append(last)
  prev=v;last=run
 if n:runs.append(last)
 # B has no identity-based category slots; this treats unknowns as an observed category, not missing.
 b=[len(counts)/n,ent(x)/math.log2(n) if n>1 else np.nan,max(counts.values())/n,
    sum(v==1 for v in counts.values())/max(1,len(counts)),sum(v*v for v in counts.values())/(n*n),
    len(counts_action)/n_known if n_known else np.nan,ent(known)/math.log2(n_known) if n_known>1 else np.nan,
    max(counts_action.values())/n_known if n_known else np.nan,
    np.mean(repeat) if repeat else np.nan,max(runs)/n if runs else np.nan]
 # S has no raw tool, actor, or dataset features.
 s=[np.mean(novelty),np.mean(novelty[:max(1,(n+1)//2)]),np.mean(novelty[n//2:]),
    float(np.median(gaps)) if gaps else np.nan, float(np.mean(gaps)) if gaps else np.nan,
    np.mean(lag2) if lag2 else np.nan,np.mean(aba) if aba else np.nan,
    np.mean([a[i]!=a[i-1] for i in range(1,n) if a[i] is not None and a[i-1] is not None]) if any(a[i] is not None and a[i-1] is not None for i in range(1,n)) else np.nan,
    len(set(zip(x,x[1:])))/(n-1) if n>1 else np.nan,
    ent([(a[i-1],a[i]) for i in range(1,n) if a[i] is not None and a[i-1] is not None]) /
    math.log2(sum(a[i] is not None and a[i-1] is not None for i in range(1,n)))
    if sum(a[i] is not None and a[i-1] is not None for i in range(1,n))>1 else np.nan]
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
  events=[e for e in r['events'] if e['login']][:128];commands=[e['command'] for e in events];timestamps=[e['time'] for e in events];id=r['id'];task=r['task'];source=r['source'];y=r['y'];actions=[ATOM_GROUP.get(c) for c in commands]
 else:
  commands=r['commands'][:128];actions=r['actions'][:128];timestamps=[None]*len(commands);id=r['trace_id'];task=r['task_group'];source='unknown';y=int(r['mode']=='agent')
 if len(commands)<2:return None
 old,audit= fingerprint_matrix(commands,actions=actions,timestamps=timestamps,window=8,min_window_events=2,max_events=128)
 b,s=features(commands);bs=np.r_[fingerprint_summarize(old['B']),fingerprint_summarize(old['S'])]
 bst=np.r_[bs,fingerprint_summarize(old['T'])]
 if PAPER_OUT:
  selected=selected_blocks(old)
  b=fingerprint_summarize(selected['B']);s=fingerprint_summarize(selected['S'])
  timed=fingerprint_summarize(selected['T'])
  bs=np.r_[b,s]
  bst=np.r_[bs,timed]
 else:
  timed=fingerprint_summarize(old['T'])
 return {'id':id,'task':task,'source':source,'y':int(y),'commands_for_model':commands,'baseline':bs,'relative_B':b,'relative_S':s,'relative_BS':np.r_[b,s],'baseline_BST':bst,'relative_BST':np.r_[b,s,timed],'n':len(commands),'unknown':sum(c not in ATOM_GROUP for c in commands),'time_audit':audit['time']}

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

def load_honey_agent(path):
 """Read only command strings actually sent to the shell; never use prompts or outputs."""
 rows=[];available=0;eligible=0;audit=collections.Counter()
 with zipfile.ZipFile(path) as archive:
  members=[n for n in archive.namelist() if n.startswith('Logs_final/') and n.endswith('.json')]
  for member in sorted(members):
   try:session=json.loads(archive.read(member))
   except (UnicodeDecodeError,json.JSONDecodeError):audit['invalid_json']+=1;continue
   available+=1;commands=[]
   # Element 0 is the session banner/system prompt. Later turns contain a
   # `raw_command` pair; this is the command dispatched to the shell.
   for turn in session[1:] if isinstance(session,list) else []:
    raw_command=None
    if isinstance(turn,list):
     for item in turn:
      if isinstance(item,list) and len(item)==2 and item[0]=='raw_command' and isinstance(item[1],str):
       raw_command=item[1];break
    if raw_command and raw_command.strip():
     commands.extend(command_heads_all(raw_command))
   audit['parsed_command_heads']+=len(commands)
   if len(commands)<2:continue
   eligible+=1
   parts=member.split('/')
   prompt=parts[1] if len(parts)>1 else 'unknown'
   environment=parts[3] if len(parts)>3 else 'unknown'
   model_family=parts[4] if len(parts)>4 else 'unknown'
   record={'trace_id':member,'task_group':f'{prompt}/{environment}','mode':'agent','commands':commands,
           'actions':[ATOM_GROUP.get(c) for c in commands]}
   row=extract(record,'CTH')
   if row is None:continue
   row.update(dataset='HoneyAgent',source=model_family,environment=environment,prompt=prompt,
              record_locator=member)
   rows.append(row)
 return rows,{'archive_sessions':available,'eligible_sessions_min2':eligible,'model_families':len({r['source'] for r in rows}),
             'environments':len({r['environment'] for r in rows}),'prompts':len({r['prompt'] for r in rows}),**dict(audit)}

start=time.monotonic();raw=[r for r in load_corpus() if r['source_dataset']=='cyber-task-horizons' and r['track'] in ('ctf','security') and r['mode'] in ('human','agent')];c=collections.Counter((r['task_group'],r['mode']) for r in raw);raw=[r for r in raw if c[r['task_group'],'human'] and c[r['task_group'],'agent']]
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
 for row in data[name]:row['dataset']=name
 assert len({r['id'] for r in data[name]})==len(data[name])


from research.experiments.behavioral_fingerprint_v2.command_categories import categorize_sequence, CATEGORY_LIST

def add_features(rows):
 # Generic action families only; omit explicit Agent tool/API family so the
 # category arm cannot win by directly reading the collection interface.
 generic_categories=[c for c in CATEGORY_LIST if c!='agent_tools']
 lookup={c:i for i,c in enumerate(generic_categories)}
 for r in rows:
  commands=r['commands_for_model']; cats=categorize_sequence(commands)
  # Unknown and explicit Agent API calls are absent from this auxiliary
  # category sequence; their events remain in the primary B/S sequence.
  ids=[lookup[x] for x in cats if x in lookup]
  freq=np.zeros(len(generic_categories));trans=np.zeros((len(generic_categories),len(generic_categories)))
  for v in ids:freq[v]+=1
  if ids:freq/=len(ids)
  for a,b in zip(ids,ids[1:]):trans[a,b]+=1
  if len(ids)>1:trans/=(len(ids)-1)
  cat=np.r_[freq,trans.ravel()];profile=command_composition_profile(commands)
  r['baseline_cat']=np.r_[r['baseline'],cat];r['relative_BS_cat']=np.r_[r['relative_BS'],cat];r['baseline_BST_cat']=np.r_[r['baseline_BST'],cat];r['relative_BST_cat']=np.r_[r['relative_BST'],cat]
  for base in ('baseline','relative_BS','baseline_cat','relative_BS_cat','baseline_BST','relative_BST','baseline_BST_cat','relative_BST_cat'):
   r[base+'_profile']=np.r_[r[base],profile]

# data rows are produced by extract() above. Their command lists are attached below.

add_features(data['CTH']);add_features(data['AIT']);rows=data['CTH']+data['AIT']
for ds in ('CTH','AIT'):
 print('cohort',ds,len(data[ds]),'H/A',sum(r['y']==0 for r in data[ds]),sum(r['y']==1 for r in data[ds]),'tasks',len({r['task'] for r in data[ds]}),flush=True)

FEATURES=['baseline','relative_BS','baseline_cat','relative_BS_cat','baseline_profile','relative_BS_profile','baseline_cat_profile','relative_BS_cat_profile']
CANDIDATES=[(f,k,p) for f in FEATURES for k,p in [('LR',.1),('LR',1),('trees',3),('trees',5)]]
if PAPER_OUT:
 CANDIDATES=[c for c in CANDIDATES if c[0] not in ('baseline_profile','baseline_cat_profile')]
AIT_TIMED_FEATURES=['baseline','relative_BS','baseline_cat','relative_BS_cat','baseline_BST','relative_BST','baseline_BST_cat','relative_BST_cat','baseline_BST_profile','relative_BST_profile','baseline_BST_cat_profile','relative_BST_cat_profile']
AIT_TIMED_CANDIDATES=[(f,k,p) for f in AIT_TIMED_FEATURES for k,p in [('LR',.1),('LR',1),('trees',3),('trees',5)]]
if PAPER_OUT:
 AIT_TIMED_CANDIDATES=[c for c in AIT_TIMED_CANDIDATES if not (c[0].startswith('baseline') and c[0].endswith('_profile'))]

def taskfold(records,n):
 mapping={}
 for ds in ('CTH','AIT'):
  tasks=sorted({r['task'] for r in records if r['dataset']==ds})
  mapping.update({t:i%n for i,t in enumerate(tasks)})
 return np.array([mapping[r['task']] for r in records])

def sourcefold(records,n):
 # CTH lacks confirmed participant IDs, so hold out CTH tasks; for AIT hold
 # out complete Human actors and Agent model families, independently by role.
 mapping={}
 for ds in ('CTH','AIT'):
  if ds=='CTH':
   groups=sorted({r['task'] for r in records if r['dataset']==ds})
   mapping.update({(ds,g):i%n for i,g in enumerate(groups)})
  else:
   for y in (0,1):
    groups=sorted({r['source'] for r in records if r['dataset']==ds and r['y']==y})
    mapping.update({(ds,y,g):i%n for i,g in enumerate(groups)})
 return np.array([mapping[(r['dataset'],r['task'])] if r['dataset']=='CTH' else mapping[(r['dataset'],r['y'],r['source'])] for r in records])

def weights(records):
 datasets={r['dataset'] for r in records}
 if len(datasets)==1:
  counts=collections.Counter(r['y'] for r in records)
  if len(counts)!=2:raise ValueError(f'Missing role training cell: {counts}')
  return np.array([len(records)/(2*counts[r['y']]) for r in records])
 counts=collections.Counter((r['dataset'],r['y']) for r in records)
 if len(counts)!=4:raise ValueError(f'Missing dataset×role training cell: {counts}')
 return np.array([len(records)/(4*counts[(r['dataset'],r['y'])]) for r in records])

def model(kind,param,core_dims=None):
 if core_dims is None:
  steps=[SimpleImputer(strategy='median',keep_empty_features=True)]
  if kind=='LR':steps.extend([StandardScaler(),LogisticRegression(C=param,solver='liblinear',max_iter=2000,random_state=SEED)])
  else:steps.append(ExtraTreesClassifier(n_estimators=120,max_depth=param,min_samples_leaf=3,n_jobs=1,random_state=SEED))
  return make_pipeline(*steps)
 core_steps=[SimpleImputer(strategy='median',keep_empty_features=True)]
 if kind=='LR':core_steps.append(StandardScaler())
 transformer=ColumnTransformer([('continuous',make_pipeline(*core_steps),slice(0,core_dims)),('B_entity_presence','passthrough',slice(core_dims,None))],remainder='drop')
 estimator=LogisticRegression(C=param,solver='liblinear',max_iter=2000,random_state=SEED) if kind=='LR' else ExtraTreesClassifier(n_estimators=120,max_depth=param,min_samples_leaf=3,n_jobs=1,random_state=SEED)
 return make_pipeline(transformer,estimator)

def estimator_for(train,candidate):
 feature,kind,param=candidate;core_name=feature[:-8] if feature.endswith('_profile') else None
 core_dims=len(train[0][core_name]) if core_name else None
 return model(kind,param,core_dims)

def fit_score(train,test,candidate):
 feat,kind,param=candidate;est=estimator_for(train,candidate);x=np.array([r[feat] for r in train]);y=np.array([r['y'] for r in train]);z=np.array([r[feat] for r in test]);est.fit(x,y,**{est.steps[-1][0]+'__sample_weight':weights(train)})
 return est.predict_proba(z)[:,1]

def task_macro(records,scores):
 result={}
 datasets=sorted({r['dataset'] for r in records})
 for ds in datasets:
  vals=[]
  for task in sorted({r['task'] for r in records if r['dataset']==ds}):
   idx=[i for i,r in enumerate(records) if r['task']==task];y=[records[i]['y'] for i in idx]
   if len(set(y))==2:vals.append(float(balanced_accuracy_score(y,(scores[idx]>=.5).astype(int))))
  result[ds]=float(np.mean(vals)) if vals else None
 if any(result[k] is None for k in result):raise ValueError('Validation lacks both-class tasks in a dataset')
 return result,float(np.mean(list(result.values())))

def select(train,fold_mode='task',candidate_list=None):
 candidate_list=CANDIDATES if candidate_list is None else candidate_list
 fold=taskfold(train,3) if fold_mode=='task' else sourcefold(train,3);out=[]
 oof_by_key={}
 for candidate in candidate_list:
  scores=np.full(len(train),np.nan)
  for f in range(3):
   fit=[r for i,r in enumerate(train) if fold[i]!=f];idx=[i for i in range(len(train)) if fold[i]==f];hold=[train[i] for i in idx];scores[idx]=fit_score(fit,hold,candidate)
  assert np.isfinite(scores).all();parts,overall=task_macro(train,scores)
  key=(candidate[0],candidate[1],candidate[2]);oof_by_key[key]=scores
  out.append({'feature':candidate[0],'classifier':candidate[1],'parameter':candidate[2],'inner_domain_task_macro_BA':overall,'inner_datasets':parts})
 return max(out,key=lambda r:r['inner_domain_task_macro_BA']),out,oof_by_key

def evaluate_grouped(records,folds,label,candidate_list=None,pure_features=('baseline','relative_BS'),fold_mode='task'):
 predictions=[];selections=[];pure_predictions=[];pure_selections=[]
 for f in sorted(set(folds)):
  train=[r for i,r in enumerate(records) if folds[i]!=f];idx=[i for i in range(len(records)) if folds[i]==f];test=[records[i] for i in idx]
  assert not ({r['task'] for r in train}&{r['task'] for r in test}) if 'task_holdout' in label else True
  best,allc,_=select(train,fold_mode,candidate_list);scores=fit_score(train,test,(best['feature'],best['classifier'],best['parameter']))
  pure=max((x for x in allc if x['feature'] in pure_features),key=lambda r:r['inner_domain_task_macro_BA'])
  pure_scores=fit_score(train,test,(pure['feature'],pure['classifier'],pure['parameter']))
  selections.append({'fold':int(f),'selected':best,'candidates':allc})
  pure_selections.append({'fold':int(f),'selected':pure})
  for r,s in zip(test,scores):predictions.append({'panel':label,'fold':int(f),'dataset':r['dataset'],'task':r['task'],'source':r['source'],'id':r['id'],'label':r['y'],'score':float(s),'prediction':int(s>=.5)})
  for r,s in zip(test,pure_scores):pure_predictions.append({'panel':label+'_pure_BS','fold':int(f),'dataset':r['dataset'],'task':r['task'],'source':r['source'],'id':r['id'],'label':r['y'],'score':float(s),'prediction':int(s>=.5)})
  print(label,'fold',int(f),'selected',best,flush=True)
 return predictions,selections,pure_predictions,pure_selections

def evaluate_ablation_arms(records,folds,label,arms,candidate_list,fold_mode='task'):
 """Nested outer-fold comparisons with hyperparameters selected inside each arm."""
 predictions=[];selections={arm:[] for arm in arms}
 for f in sorted(set(folds)):
  train=[r for i,r in enumerate(records) if folds[i]!=f]
  idx=[i for i in range(len(records)) if folds[i]==f];test=[records[i] for i in idx]
  for arm,feature_names in arms.items():
   candidates=[c for c in candidate_list if c[0] in feature_names]
   best,allc,_=select(train,fold_mode,candidates)
   scores=fit_score(train,test,(best['feature'],best['classifier'],best['parameter']))
   selections[arm].append({'fold':int(f),'selected':best,'candidates':allc})
   for r,s in zip(test,scores):
    predictions.append({'panel':label,'arm':arm,'fold':int(f),'dataset':r['dataset'],'task':r['task'],
                        'source':r['source'],'id':r['id'],'label':r['y'],'score':float(s),
                        'prediction':int(s>=.5)})
  print(label,'ablation fold',int(f),'complete',flush=True)
 summaries={arm:summarize_metrics([r for r in predictions if r['arm']==arm]) for arm in arms}
 return predictions,selections,summaries

def summarize_metrics(predictions):
 summary={};rng=np.random.default_rng(SEED)
 for ds in ('CTH','AIT'):
  p=[z for z in predictions if z['dataset']==ds]
  if not p:continue
  y=np.array([z['label'] for z in p]);score=np.array([z['score'] for z in p]);pr=np.array([z['prediction'] for z in p]);cm=confusion_matrix(y,pr,labels=[0,1]);tn,fp,fn,tp=cm.ravel();task=[]
  for t in sorted({z['task'] for z in p}):
   q=[z for z in p if z['task']==t]
   if len({z['label'] for z in q})==2:task.append(balanced_accuracy_score([z['label'] for z in q],[z['prediction'] for z in q]))
  idx=rng.integers(0,len(task),(10000,len(task)))
  summary[ds]={'runs':len(p),'human':int((y==0).sum()),'agent':int((y==1).sum()),'tasks_both_roles':len(task),'task_macro_BA':float(np.mean(task)),'task_ci95':np.quantile(np.array(task)[idx].mean(1),[.025,.975]).tolist(),'pooled_AUROC':float(roc_auc_score(y,score)),'human_fpr':float(fp/(tn+fp)),'agent_fnr':float(fn/(fn+tp)),'confusion':cm.tolist()}
 return summary

def write_predictions(filename,items):
 if not items:return
 with (OUT/filename).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)

outer=taskfold(rows,5);pred,selections,pure_pred,pure_selections=evaluate_grouped(rows,outer,'task_holdout')
# Persist completed task-fold outcomes before later adapter/model work.
write_predictions('nested_predictions.csv',pred);write_predictions('nested_pure_bs_predictions.csv',pure_pred)
TASK_ABLATION_ARMS={
 'compact_BS':['baseline','relative_BS'],
 'B_action_families':['baseline_cat','relative_BS_cat'],
 'B_command_repertoire':['baseline_profile','relative_BS_profile'],
 'expanded_BS':['baseline_cat_profile','relative_BS_cat_profile'],
}
if PAPER_OUT:
 TASK_ABLATION_ARMS['compact_BS']=['baseline']
 TASK_ABLATION_ARMS['B_action_families']=['baseline_cat']
nested_ablation_pred,nested_ablation_selections,nested_ablation_summary=evaluate_ablation_arms(
 rows,outer,'task_holdout',TASK_ABLATION_ARMS,CANDIDATES)
write_predictions('nested_ablation_predictions.csv',nested_ablation_pred)
# External AIT source groups are only ever present in the relevant test fold.
ait=data['AIT'];humans=sorted({r['source'] for r in ait if r['y']==0});agents=sorted({r['source'] for r in ait if r['y']==1});source_map={(0,v):i%3 for i,v in enumerate(humans)};source_map.update({(1,v):i%3 for i,v in enumerate(agents)})
actor_predictions=[];actor_selection=[];actor_pure_predictions=[];actor_pure_selection=[]
for f in range(3):
 test=[r for r in ait if source_map[(r['y'],r['source'])]==f];train=data['CTH']+[r for r in ait if source_map[(r['y'],r['source'])]!=f];best,candidates,_=select(train,'source');scores=fit_score(train,test,(best['feature'],best['classifier'],best['parameter']));pure=max((x for x in candidates if x['feature'] in ('baseline','relative_BS')),key=lambda r:r['inner_domain_task_macro_BA']);pure_scores=fit_score(train,test,(pure['feature'],pure['classifier'],pure['parameter']));actor_selection.append({'fold':f,'selected':best,'candidates':candidates});actor_pure_selection.append({'fold':f,'selected':pure})
 for r,s in zip(test,scores):actor_predictions.append({'panel':'AIT_source_holdout','fold':f,'dataset':r['dataset'],'task':r['task'],'source':r['source'],'id':r['id'],'label':r['y'],'score':float(s),'prediction':int(s>=.5)})
 for r,s in zip(test,pure_scores):actor_pure_predictions.append({'panel':'AIT_source_holdout_pure_BS','fold':f,'dataset':r['dataset'],'task':r['task'],'source':r['source'],'id':r['id'],'label':r['y'],'score':float(s),'prediction':int(s>=.5)})
 print('AIT_source_holdout fold',f,'selected',best,flush=True)
write_predictions('ait_source_predictions.csv',actor_predictions);write_predictions('ait_source_pure_bs_predictions.csv',actor_pure_predictions)

# Strict cross-dataset transfer: train and select within one dataset only,
# then evaluate once on every eligible trace from the other dataset.
cross_dataset_results={};cross_dataset_predictions=[];cross_dataset_pure_predictions=[]
for train_name,test_name,selection_mode in [('AIT','CTH','source'),('CTH','AIT','task')]:
 train=data[train_name];test=data[test_name];best,candidates,_=select(train,selection_mode,CANDIDATES)
 scores=fit_score(train,test,(best['feature'],best['classifier'],best['parameter']))
 pure=max((x for x in candidates if x['feature'] in ('baseline','relative_BS')),key=lambda r:r['inner_domain_task_macro_BA'])
 pure_scores=fit_score(train,test,(pure['feature'],pure['classifier'],pure['parameter']))
 direction=f'{train_name}_to_{test_name}';selected_rows=[];pure_rows=[]
 for r,s in zip(test,scores):
  row={'panel':direction,'fold':-1,'dataset':r['dataset'],'task':r['task'],'source':r['source'],'id':r['id'],'label':r['y'],'score':float(s),'prediction':int(s>=.5)};cross_dataset_predictions.append(row);selected_rows.append(row)
 for r,s in zip(test,pure_scores):
  row={'panel':direction+'_compact_BS','fold':-1,'dataset':r['dataset'],'task':r['task'],'source':r['source'],'id':r['id'],'label':r['y'],'score':float(s),'prediction':int(s>=.5)};cross_dataset_pure_predictions.append(row);pure_rows.append(row)
 cross_dataset_results[direction]={'train_dataset':train_name,'test_dataset':test_name,'training_samples':len(train),'test_samples':len(test),'inner_selection_mode':selection_mode,'selected':best,'compact_BS_selection':pure,'selected_summary':summarize_metrics(selected_rows),'compact_BS_summary':summarize_metrics(pure_rows)}
 print('cross_dataset',direction,'selected',best,'target_summary',cross_dataset_results[direction]['selected_summary'],flush=True)
write_predictions('cross_dataset_predictions.csv',cross_dataset_predictions);write_predictions('cross_dataset_compact_bs_predictions.csv',cross_dataset_pure_predictions)

# Hold out each CTH benchmark family in turn. This tests benchmark-family
# novelty within the CTH event view, not transfer to a new collector.
cth=data['CTH'];cth_benchmarks=sorted({r['task'].split('/')[1] for r in cth})
cth_benchmark_predictions=[];cth_benchmark_pure_predictions=[];cth_benchmark_selections={}
for benchmark in cth_benchmarks:
 test=[r for r in cth if r['task'].split('/')[1]==benchmark]
 train=data['AIT']+[r for r in cth if r['task'].split('/')[1]!=benchmark]
 best,candidates,_=select(train,'task',CANDIDATES)
 scores=fit_score(train,test,(best['feature'],best['classifier'],best['parameter']))
 pure=max((x for x in candidates if x['feature'] in ('baseline','relative_BS')),
          key=lambda r:r['inner_domain_task_macro_BA'])
 pure_scores=fit_score(train,test,(pure['feature'],pure['classifier'],pure['parameter']))
 cth_benchmark_selections[benchmark]={'tasks':len({r['task'] for r in test}),
     'traces':len(test),'selected':best,'compact_BS':pure}
 for r,s in zip(test,scores):
  cth_benchmark_predictions.append({'panel':'CTH_benchmark_holdout','benchmark':benchmark,
      'fold':benchmark,'dataset':r['dataset'],'task':r['task'],'source':r['source'],
      'id':r['id'],'label':r['y'],'score':float(s),'prediction':int(s>=.5)})
 for r,s in zip(test,pure_scores):
  cth_benchmark_pure_predictions.append({'panel':'CTH_benchmark_holdout_compact_BS',
      'benchmark':benchmark,'fold':benchmark,'dataset':r['dataset'],'task':r['task'],
      'source':r['source'],'id':r['id'],'label':r['y'],'score':float(s),
      'prediction':int(s>=.5)})
 print('CTH_benchmark_holdout',benchmark,'tasks',len({r['task'] for r in test}),
       'selected',best,'compact',pure,flush=True)
cth_benchmark_summary=summarize_metrics(cth_benchmark_predictions)
cth_benchmark_pure_summary=summarize_metrics(cth_benchmark_pure_predictions)
cth_benchmark_family_summaries={
 benchmark:{
  'tasks':cth_benchmark_selections[benchmark]['tasks'],
  'traces':cth_benchmark_selections[benchmark]['traces'],
  'expanded_BS':summarize_metrics([r for r in cth_benchmark_predictions
                                   if r['benchmark']==benchmark])['CTH'],
  'compact_BS':summarize_metrics([r for r in cth_benchmark_pure_predictions
                                 if r['benchmark']==benchmark])['CTH']
 } for benchmark in cth_benchmarks
}
write_predictions('cth_benchmark_holdout_predictions.csv',cth_benchmark_predictions)
write_predictions('cth_benchmark_holdout_compact_bs_predictions.csv',cth_benchmark_pure_predictions)

# AIT-only timing arm: T is observed from the same auditd launch timestamps
# for every AIT record, but CTH has no compatible command-level clock.
ait_timed_candidates=AIT_TIMED_CANDIDATES
ait_time_outer=taskfold(ait,5)
ait_time_task,ait_time_task_sel,ait_time_task_pure,ait_time_task_pure_sel=evaluate_grouped(ait,ait_time_outer,'AIT_T_task_holdout',ait_timed_candidates,('baseline_BST','relative_BST'))
ait_source_outer=sourcefold(ait,3)
ait_time_source,ait_time_source_sel,ait_time_source_pure,ait_time_source_pure_sel=evaluate_grouped(ait,ait_source_outer,'AIT_T_source_holdout',ait_timed_candidates,('baseline_BST','relative_BST'),'source')
AIT_TIMED_ABLATION_ARMS={
 'compact_BST':['baseline_BST','relative_BST'],
 'B_action_families_BST':['baseline_BST_cat','relative_BST_cat'],
 'B_command_repertoire_BST':['baseline_BST_profile','relative_BST_profile'],
 'expanded_BST':['baseline_BST_cat_profile','relative_BST_cat_profile'],
}
if PAPER_OUT:
 AIT_TIMED_ABLATION_ARMS['compact_BST']=['baseline_BST']
 AIT_TIMED_ABLATION_ARMS['B_action_families_BST']=['baseline_BST_cat']
ait_time_task_ablation,ait_time_task_ablation_sel,ait_time_task_ablation_summary=evaluate_ablation_arms(
 ait,ait_time_outer,'AIT_T_task_holdout',AIT_TIMED_ABLATION_ARMS,ait_timed_candidates)
ait_time_source_ablation,ait_time_source_ablation_sel,ait_time_source_ablation_summary=evaluate_ablation_arms(
 ait,ait_source_outer,'AIT_T_source_holdout',AIT_TIMED_ABLATION_ARMS,ait_timed_candidates,'source')
write_predictions('ait_timed_task_predictions.csv',ait_time_task);write_predictions('ait_timed_task_pure_bst_predictions.csv',ait_time_task_pure)
write_predictions('ait_timed_source_predictions.csv',ait_time_source);write_predictions('ait_timed_source_pure_bst_predictions.csv',ait_time_source_pure)
write_predictions('ait_timed_task_ablation_predictions.csv',ait_time_task_ablation)
write_predictions('ait_timed_source_ablation_predictions.csv',ait_time_source_ablation)
ait_timed_final,ait_timed_allc,_=select(ait,'source',ait_timed_candidates)
ait_timing={'cohort':{'runs':len(ait),'human':sum(r['y']==0 for r in ait),'agent':sum(r['y']==1 for r in ait),'tasks':len({r['task'] for r in ait}),'participants':len({r['source'] for r in ait if r['y']==0}),'agent_model_families':len({r['source'] for r in ait if r['y']==1}),'runs_with_valid_time_gaps':sum(r['time_audit']['valid_gaps']>0 for r in ait),'valid_launch_intervals':sum(r['time_audit']['valid_gaps'] for r in ait)},'candidate_count':len(ait_timed_candidates),'task_holdout':{'selected':summarize_metrics(ait_time_task),'pure_BST':summarize_metrics(ait_time_task_pure),'folds':ait_time_task_sel,'pure_folds':ait_time_task_pure_sel},'source_holdout':{'selected':summarize_metrics(ait_time_source),'pure_BST':summarize_metrics(ait_time_source_pure),'folds':ait_time_source_sel,'pure_folds':ait_time_source_pure_sel},'all_data_source_group_selection':{'selected':ait_timed_final,'candidates':ait_timed_allc}}

best,allc,_=select(rows,'source');pure_best=max((x for x in allc if x['feature'] in ('baseline','relative_BS')),key=lambda r:r['inner_domain_task_macro_BA']);final=estimator_for(rows,(best['feature'],best['classifier'],best['parameter']));final.fit(np.array([r[best['feature']] for r in rows]),np.array([r['y'] for r in rows]),**{final.steps[-1][0]+'__sample_weight':weights(rows)});pure_final=estimator_for(rows,(pure_best['feature'],pure_best['classifier'],pure_best['parameter']));pure_final.fit(np.array([r[pure_best['feature']] for r in rows]),np.array([r['y'] for r in rows]),**{pure_final.steps[-1][0]+'__sample_weight':weights(rows)})
# Freeze chosen configuration and training-only model before reading external data.
frozen={'feature':best['feature'],'feature_interpretation':'Expanded B/S fingerprint; the B block includes a fixed 279-slot command-presence repertoire profile.','classifier':best['classifier'],'parameter':best['parameter'],'threshold':0.5,'training_samples':len(rows),'selection':best,'candidates':allc}
(OUT/'frozen_model_manifest.json').write_text(json.dumps(frozen,indent=2)+'\n')
pure_frozen={'feature':pure_best['feature'],'feature_interpretation':'Compact sequence-statistics-only B/S control; no identity-specific command slots.','classifier':pure_best['classifier'],'parameter':pure_best['parameter'],'threshold':0.5,'training_samples':len(rows),'selection':pure_best}
(OUT/'frozen_pure_bs_manifest.json').write_text(json.dumps(pure_frozen,indent=2)+'\n')
print('Frozen pooled configuration',best,'pure B/S',pure_best,flush=True)

external={}
kypo=[];kypo_available=0
with (ROOT/'research/results/human_task_supplement_v1/trace_registry.csv').open() as f:registry={x['trace_id']:x for x in csv.DictReader(f)}
with (ROOT/'research/results/human_task_supplement_v1/evidence.jsonl').open() as f:
 for line in f:
  item=json.loads(line);meta=registry[item['trace_id']]
  if meta['mode']!='human':continue
  kypo_available+=1;commands=item['commands']; rr={'trace_id':item['trace_id'],'task_group':meta['task_group'],'mode':'human','commands':commands,'actions':[ATOM_GROUP.get(c) for c in commands]};out=extract(rr,'CTH')
  if out is not None:out.update(dataset='KYPO',source=meta['participant_id']);kypo.append(out)
add_features(kypo);external['KYPO-Human']=kypo
agent=[];agent_available=0
for rr in load_corpus():
 if rr['source_dataset']!='pagarsky/agent-trace' or rr['mode']!='agent':continue
 agent_available+=1
 out=extract(rr,'CTH')
 if out is not None:out.update(dataset='AgentTrace',source=rr.get('model','unknown'));agent.append(out)
add_features(agent);external['AgentTrace-Agent']=agent
antieval=[];antieval_available=0
for rr in load_corpus():
 if rr['source_dataset']!='antieval/cybench-trajectories' or rr['mode']!='agent':continue
 antieval_available+=1
 out=extract(rr,'CTH')
 if out is not None:out.update(dataset='AntiEval-CyBench',source=rr.get('model','unknown'),environment='cybench');antieval.append(out)
add_features(antieval);external['AntiEval-CyBench-Agent']=antieval
external_availability={'KYPO-Human':kypo_available,'AgentTrace-Agent':agent_available,
                       'AntiEval-CyBench-Agent':antieval_available}
honey_path=ROOT/'research/data/raw/external/honey_for_agent/Logs_final.zip'
honey,honey_audit=load_honey_agent(honey_path)
add_features(honey);external['HoneyAgent-Agent']=honey
external_availability['HoneyAgent-Agent']=honey_audit['archive_sessions']
external_results={};external_predictions=[]
for name,records in external.items():
 external_results[name]={}
 for conf,est,feature in [('selected_augmented',final,best['feature']),('pure_BS',pure_final,pure_best['feature'])]:
  scores=est.predict_proba(np.array([r[feature] for r in records]))[:,1];positive=scores>=.5;label=records[0]['y'];error=positive if label==0 else ~positive
  def grouped_error(field):
   groups=sorted({str(r.get(field,'')) for r in records if r.get(field,'')})
   vals=[float(np.mean(error[[i for i,r in enumerate(records) if str(r.get(field,''))==g]])) for g in groups]
   return {'groups':len(vals),'mean':float(np.mean(vals)),'median':float(np.median(vals)),
           'min':float(np.min(vals)),'max':float(np.max(vals))} if vals else None
  available=external_availability[name]
  eligible=(honey_audit['eligible_sessions_min2'] if name=='HoneyAgent-Agent' else len(records))
  external_results[name][conf]={'runs':len(records),'available_records':available,'eligible_records':eligible,
      'coverage_of_available':len(records)/max(1,available),'coverage_of_eligible':len(records)/max(1,eligible),
      'tasks':len({r['task'] for r in records}),'groups':len({r['source'] for r in records}),
      'label':'Human' if label==0 else 'Agent','error_rate':float(np.mean(error)),
      'group_error_rate_summary':grouped_error('source'),'environment_error_rate_summary':grouped_error('environment'),
      'prompt_error_rate_summary':grouped_error('prompt'),'note':'one-class external diagnostic; no joint BA'}
  for r,s in zip(records,scores):
   external_predictions.append({'source':name,'configuration':conf,'task':r['task'],'group':r['source'],
      'model_family':r.get('source',''),'environment':r.get('environment',''),'prompt':r.get('prompt',''),
      'record_locator':r.get('record_locator',''),'id':r['id'],'label':r['y'],'score':float(s),
      'prediction':int(s>=.5)})
 print('external',name,{c:{k:v for k,v in x.items() if k not in ('group_error_rate_summary',)} for c,x in external_results[name].items()},flush=True)

write_predictions('external_predictions.csv',external_predictions)
dependency_paths=[Path(__file__),ROOT/'research/results/behavior_corpus_v1/trace_registry.csv',ROOT/'research/results/behavior_corpus_v1/evidence.jsonl',ROOT/'research/results/human_task_supplement_v1/trace_registry.csv',ROOT/'research/results/human_task_supplement_v1/evidence.jsonl',ROOT/'research/experiments/log_fingerprint_pilot_v1/run.py',ROOT/'research/experiments/overnight_fingerprint_v1/run.py',ROOT/'research/scripts/build_behavior_corpus_v1.py',ROOT/'research/experiments/behavioral_fingerprint_v2/command_categories.py',ROOT/'attackagent/fingerprint_v2.py',ROOT/'attackagent/traces.py',honey_path]+[raw_root/q for q in sorted(by_path)]
info={'status':'exploratory; source corpora, external adapters and related experiments previously inspected','event_view':'CTH CTF+security recovered shell heads; AIT audit exec; no initialization filtering; no comparable T','category_policy':'generic action categories only; explicit agent_tools and unknown events excluded from category augmentation but retained in core B/S event sequence','profile_policy':'expanded B includes the 279-slot fixed command-presence repertoire profile; taxonomy is corpus-independent but uses command identity, unlike compact sequence-statistics-only B/S controls','candidate_policy':'32 pooled candidates (8 fingerprint variants × 2 logistic C values × 2 ExtraTrees depths); 48 AIT timing candidates (12 variants × 2 logistic C values × 2 ExtraTrees depths); B repertoire inclusion was motivated by earlier exploratory diagnostics','recovery_audit':dict(audit),'cohorts':{k:{'n':len(v),'human':sum(r['y']==0 for r in v),'agent':sum(r['y']==1 for r in v),'tasks':len({r['task'] for r in v})} for k,v in data.items()},'nested_task_summary':summarize_metrics(pred),'outer_selections':selections,'nested_pure_BS_summary':summarize_metrics(pure_pred),'outer_pure_BS_selections':pure_selections,'nested_ablation_summary':nested_ablation_summary,'nested_ablation_selections':nested_ablation_selections,'ait_source_summary':summarize_metrics(actor_predictions),'ait_source_folds':{f'{y}:{g}':f for (y,g),f in source_map.items()},'ait_source_inner_selection':'CTH task-group and AIT participant/model-family holdout; 3 folds; AIT task families can overlap across train/test','ait_source_selections':actor_selection,'ait_source_pure_BS_summary':summarize_metrics(actor_pure_predictions),'ait_source_pure_BS_selections':actor_pure_selection,'cross_dataset_transfer':cross_dataset_results,'ait_timing':ait_timing,'ait_timing_ablation':{'task_holdout':{'summary':ait_time_task_ablation_summary,'selections':ait_time_task_ablation_sel},'source_holdout':{'summary':ait_time_source_ablation_summary,'selections':ait_time_source_ablation_sel}},'final_selection':frozen,'final_pure_BS_selection':pure_frozen,'external_one_class':external_results,'external_source_audit':{'HoneyAgent-Agent':honey_audit,'archive_sha256':hashlib.sha256(honey_path.read_bytes()).hexdigest(),'license_status':'Zenodo record did not state a license; local exploratory evaluation only, no redistribution'},'elapsed_seconds':time.monotonic()-start,'hashes':{str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in dependency_paths}}
info['cth_benchmark_holdout']={'description':'Leave one CTH benchmark family out; train on AIT plus other CTH benchmark families; not a new-collector transfer test','summary':cth_benchmark_summary,'compact_BS_summary':cth_benchmark_pure_summary,'fold_selections':cth_benchmark_selections,'per_family':cth_benchmark_family_summaries}
if PAPER_OUT:
 info['selected_window_measurements']=SCALAR_LEGACY_IDS
 info['selected_pairwise_signature_measurements']=SIGNATURE_LEGACY_IDS
(OUT/'results.json').write_text(json.dumps(info,indent=2)+'\n')
print(json.dumps({'nested_task':info['nested_task_summary'],'nested_pure_BS':info['nested_pure_BS_summary'],'ait_source':info['ait_source_summary'],'ait_source_pure_BS':info['ait_source_pure_BS_summary'],'ait_timing_task':ait_timing['task_holdout']['selected'],'ait_timing_task_pure_BST':ait_timing['task_holdout']['pure_BST'],'ait_timing_source':ait_timing['source_holdout']['selected'],'ait_timing_source_pure_BST':ait_timing['source_holdout']['pure_BST'],'ait_timing_final':ait_timed_final,'final':best,'final_pure_BS':pure_best,'external':external_results,'seconds':info['elapsed_seconds']},indent=2),flush=True)
