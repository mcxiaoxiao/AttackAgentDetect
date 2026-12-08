"""Nested training-task S-subset selection; developmental, not independent testing."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from research.experiments.same_mode_bst import optimize_s_gallery as opt
from research.experiments.bst_redesign_20261123.features import make_features
opt.core.make_features=make_features
opt.ARM_SPEC={name:{'s':s,'hard_negative_multiplier':1.0} for name,s in [
    ('E','none'),('base','none'),('S_all','all'),('S_revisit','revisit'),
    ('S_return','return'),('S_reuse','reuse')]}
opt.ARM_COMPLEXITY={'E':0,'base':1,'S_revisit':2,'S_return':2,'S_reuse':2,'S_all':3}
def compact_s_features(evidence, blocks, pairlist, custom, variant, dataset):
    if variant=='E': return evidence
    parts=[evidence,blocks['B']]
    if dataset=='ait': parts.append(blocks['T'])
    name=opt.ARM_SPEC[variant]['s']
    sl={'all':slice(0,18),'revisit':slice(0,6),'return':slice(6,12),'reuse':slice(12,18)}
    if name!='none': parts.append(blocks['S'][:,sl[name]])
    return np.column_stack(parts)
opt.s_features=compact_s_features
if __name__=='__main__': opt.main()
