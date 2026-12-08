#!/usr/bin/env python3
"""Plot the frozen-core exact-mixture baseline from measured task means."""
import json,pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mixture_plot_style import (
 COLORS, METRICS, add_legend, configure_style, create_axes,
 draw_series, style_axis,
)
ROOT=pathlib.Path(__file__).resolve().parents[3]
d=json.loads((ROOT/'research/results/association_fingerprint_v3/exact_mixture.json').read_text())
configure_style()
fig,axes=create_axes()
for col,(metric,title) in enumerate(METRICS):
 ax=axes[col]
 for method in COLORS:
  series=sorted([r for r in d['results'] if r['method']==method],key=lambda r:r['agent_fraction']); x=[r['agent_fraction']*100 for r in series]; y=[r[metric]*100 for r in series]
  draw_series(ax,method,x,y)
  lows=[];highs=[]
  for r in series:
   count=round(r['agent_fraction']*32);v=np.array([arr[col] for arr in d['task_means'][f'{count}:{method}'].values()]);rng=np.random.default_rng(20261103);boot=v[rng.integers(0,len(v),(10000,len(v)))].mean(axis=1);lo,hi=np.quantile(boot,[.025,.975])*100;lows.append(lo);highs.append(hi)
  ax.fill_between(x,lows,highs,color=COLORS[method],alpha=.11,linewidth=0)
 style_axis(ax,col,title)
add_legend(fig,axes)
for base in [ROOT/'research/paper/figures/exact-mixture-v3',ROOT/'site/assets/association-fingerprint-v3/exact-mixture-v3']:
 for ext in ('pdf','png','svg'):
  fig.savefig(str(base)+'.'+ext,dpi=180,bbox_inches='tight',facecolor='white')
print('Generated exact-mixture figure from per-task measurements.')
