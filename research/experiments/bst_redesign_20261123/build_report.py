"""Build exploratory redesign table and paired block-removal figure."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
RES=ROOT/'research/results/bst_redesign_20261123_candidate2'
PAPER=ROOT/'research/paper'
ARMS={'CTH':['E','B','S','BS'], 'AIT':['E','B','S','T','BS','BT','ST','BST']}
LABEL={'E':'E','B':'E+B','S':'E+S','T':'E+T','BS':'E+B+S','BT':'E+B+T','ST':'E+S+T','BST':'E+B+S+T'}
MET=['hit1','ba','fmr','fsr','no_match_accept']
RANK_PATH=RES/'cross_mode_ranking.json'

def color(v, ref, k):
    d=(v-ref)*100
    value=f'{v*100:.2f}'
    if abs(d)<1: return value
    good=(d>0)==(k in ('hit1','ba'))
    level='Light' if abs(d)<3 else 'Mid' if abs(d)<8 else 'Deep'
    return r'\cellcolor{Abl'+('Good' if good else 'Bad')+level+'}'+value

lines=[r'\begin{table}[!htbp]',r'\centering\footnotesize',
 r'\caption{B/S/T retrieval ablation with fragment-reuse S on matched galleries. CTH has 17 tasks (85 traces); AIT has 12 tasks (109 traces). Each positive shares task and recorded mode; same-task cross-mode pairs are negative. Rates are task-macro percentages. HA outrank is the share of matched galleries where the same-task cross-mode negative scores above the positive, with half credit for ties. Teal and red indicate favorable and unfavorable changes versus E within each dataset; differences below one percentage point are unshaded. No-match is the share of positive-withheld galleries with any accepted candidate.}',
 r'\label{tab:compact-bst}',r'\renewcommand{\arraystretch}{1.06}',r'\setlength{\tabcolsep}{3.2pt}',r'\begin{tabularx}{\linewidth}{@{}>{\centering\arraybackslash}p{.09\linewidth}>{\centering\arraybackslash}p{.14\linewidth}*{6}{>{\centering\arraybackslash}X}@{}}',r'\toprule',r'Data & Features & Hit@1 $\uparrow$ & BA $\uparrow$ & FMR $\downarrow$ & FSR $\downarrow$ & No-match $\downarrow$ & HA outrank $\downarrow$ \\',r'\midrule']
cross_mode=json.loads(RANK_PATH.read_text())
for dataset,arms in ARMS.items():
    metrics=json.loads((RES/f'{dataset.lower()}_metrics.json').read_text())
    ref=metrics['mode:xgb:E']
    for i,arm in enumerate(arms):
        v=metrics[f'mode:xgb:{arm}']
        fields=[dataset if i==0 else '', LABEL[arm]]
        fields += [f'{v[k]["value"]*100:.2f}' if arm=='E' else color(v[k]['value'],ref[k]['value'],k) for k in MET]
        rank=cross_mode[dataset.lower()][arm]['outrank']
        rank_ref=cross_mode[dataset.lower()]['E']['outrank']
        fields.append(f'{rank*100:.2f}' if arm=='E' else color(rank,rank_ref,'cross_mode_outrank'))
        lines.append(' & '.join(fields)+r' \\')
    if dataset=='CTH': lines.append(r'\midrule')
lines.extend([r'\bottomrule',r'\end{tabularx}',r'\end{table}',''])
# Keep the authoritative table directly in the main TeX file.
main = PAPER/'human-agent-fingerprint-main.tex'
source = main.read_text()
start = '% BEGIN COMPACT BST TABLE'
end = '% END COMPACT BST TABLE'
if start in source and end in source:
    before, remainder = source.split(start, 1)
    _, after = remainder.split(end, 1)
    main.write_text(before + start + '\n' + '\n'.join(lines).rstrip() + '\n' + end + after)

# Paired task-cluster differences. Candidate-task reuse is not captured.
rows=[]; rng=np.random.default_rng(20261123)
for dataset,full,others in [('CTH','BS',[('B','S'),('S','B')]),('AIT','BST',[('B','ST'),('S','BT'),('T','BS')])]:
    data=pd.read_csv(RES/f'{dataset.lower()}_task_metrics.csv')
    data=data[(data.target=='mode')&(data.learner=='xgb')]
    base=data[data.arm==full].set_index('query_task').sort_index()
    for missing,arm in others:
        ref=data[data.arm==arm].set_index('query_task').sort_index()
        assert ref.index.equals(base.index)
        ids=rng.integers(0,len(base),size=(10000,len(base)))
        for metric,sign in [('hit1',1),('no_match_accept',-1)]:
            delta=(base[metric].to_numpy()-ref[metric].to_numpy())*100*sign
            lo,hi=np.quantile(delta[ids].mean(axis=1),[.025,.975])
            rows.append({'data':dataset,'block':missing,'metric':metric,'mean':float(delta.mean()),'low':float(lo),'high':float(hi)})
(RES/'leave_one_block_out.json').write_text(json.dumps(rows,indent=2)+'\n')
fig, axes=plt.subplots(1,2,figsize=(9.5,3.1),sharey=True,layout='constrained')
names=['CTH · B','CTH · S','AIT · B','AIT · S','AIT · T']
for ax,(metric,title) in zip(axes,[('hit1','Hit@1: higher is better'),('no_match_accept','No-match: lower is better')]):
    subset=[x for x in rows if x['metric']==metric]
    y=np.arange(len(subset)); means=np.array([x['mean'] for x in subset]); low=np.array([x['low'] for x in subset]); high=np.array([x['high'] for x in subset])
    ax.axvline(0,color='#9aa9af',lw=.8,zorder=0)
    ax.errorbar(means,y,xerr=[means-low,high-means],fmt='none',ecolor='#5c737d',elinewidth=1,capsize=2,zorder=1)
    ax.scatter(means,y,c=['#238b8e' if x>=0 else '#bd7075' for x in means],s=33,zorder=2)
    ax.set_title(title,loc='left',fontweight='bold',fontsize=10,color='#1b3640')
    ax.set_xlabel('Hit@1 difference (pp)' if metric=='hit1' else 'No-match reduction (pp)',fontsize=9)
    ax.grid(axis='x',alpha=.15); ax.spines[['top','right','left']].set_visible(False); ax.tick_params(axis='both',length=0,labelsize=8)
    ax.set_yticks(y,names); ax.invert_yaxis()
fig.suptitle('Contribution when each block is removed',x=.02,ha='left',fontweight='bold',fontsize=12,color='#1b3640')
for ext in ['pdf','png']:
    fig.savefig(PAPER/f'figures/bst-redesign-ablation.{ext}',dpi=200,bbox_inches='tight')
