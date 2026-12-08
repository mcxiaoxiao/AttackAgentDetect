"""Compact event-agnostic BST candidate for the frozen command-log experiment.

Symbols and actions are supplied by an adapter; this module does not define a
fixed vocabulary. Cross-source comparability is the caller's responsibility.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from attackagent.fingerprint_v2 import fingerprint_matrix, summarize, command_composition_profile
from research.experiments.matched_fingerprint_v1 import run as base


def make_features(rows, train, minimum):
    docs = [' '.join(r['commands'][:128]) or 'EMPTYTOKEN' for r in rows]
    acts = [base.action_bigram_text(r['actions'][:128]) if hasattr(base, 'action_bigram_text') else ' '.join(str(a)+'__'+str(b) for a,b in zip(r['actions'],r['actions'][1:]) if a is not None and b is not None) or 'EMPTYTOKEN' for r in rows]
    matrices = []
    for corpus in (docs, acts):
        vectorizer = TfidfVectorizer(ngram_range=(1,2) if corpus is docs else (1,1), token_pattern=r'(?u)\b[\w.+-]+\b')
        vectorizer.fit([corpus[i] for i in train])
        matrices.append(vectorizer.transform(corpus))
    raw, valid, symbols = {k: [] for k in 'BST'}, {k: [] for k in 'BST'}, []
    for row in rows:
        events = row['commands'][:128]
        symbols.append(set(events))
        blocks, _ = fingerprint_matrix(events, actions=row['actions'][:128], timestamps=row['timestamps'], window=8, min_window_events=minimum, max_events=128)
        if blocks is None:
            vectors = {'B': np.full(12, np.nan), 'S': np.full(18, np.nan), 'T': np.full(18, np.nan)}
        else:
            vectors = {'B': summarize(blocks['B'][:, [0,1,2,7]]),
                       'S': summarize(blocks['S'][:, 1:7]),
                       'T': summarize(blocks['T'][:, :6])}
        for k in 'BST':
            valid[k].append(bool(np.isfinite(vectors[k]).any()))
            raw[k].append(vectors[k])
    transformed = {}
    for k in 'BST':
        values = np.asarray(raw[k])
        valid[k] = np.asarray(valid[k])
        imp = SimpleImputer(strategy='median', keep_empty_features=True).fit(values[train])
        scale = StandardScaler().fit(imp.transform(values[train]))
        transformed[k] = scale.transform(imp.transform(values))
    lengths = np.log1p([len(r['commands'][:128]) for r in rows])
    presence = np.asarray([command_composition_profile(r['commands'][:128]) for r in rows], dtype=bool)
    def features(pairlist):
        a=np.array([p[0] for p in pairlist]); b=np.array([p[1] for p in pairlist])
        evidence=np.column_stack([np.asarray(m[a].multiply(m[b]).sum(axis=1)).ravel() for m in matrices])
        blocks={k: np.abs(v[a]-v[b]) for k,v in transformed.items()}
        dynamic_overlap=np.asarray([len(symbols[i]&symbols[j])/len(symbols[i]|symbols[j]) if symbols[i]|symbols[j] else np.nan for i,j in zip(a,b)])
        blocks['B']=np.column_stack([blocks['B'], np.abs(lengths[a]-lengths[b]), (lengths[a]+lengths[b])/2, dynamic_overlap])
        blocks['W']=blocks['B'][:,:-1]
        missing={k: ~(valid[k][a] & valid[k][b]) for k in 'BST'}
        missing['B'] |= ~np.isfinite(dynamic_overlap)
        missing['W']=missing['B'].copy()
        union=np.logical_or(presence[a],presence[b]).sum(axis=1)
        overlap=np.divide(np.logical_and(presence[a],presence[b]).sum(axis=1),union,out=np.zeros(len(a)),where=union!=0)
        control=np.column_stack([np.abs(lengths[a]-lengths[b]),(lengths[a]+lengths[b])/2,overlap])
        return evidence,blocks,missing,control
    return features
