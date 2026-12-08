"""Exploratory E+length/presence factorial ablation with inner-fold gallery guards."""
import argparse
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.experiments.bst_fair_tradeoff_20261125 import fair_guard_core as opt
from research.experiments.bst_redesign_20261123.candidate2 import run as candidate

def feature_map(rows, train, minimum):
    inner = candidate.make_features(rows, train, minimum)
    def apply(pairs):
        e, blocks, missing, controls = inner(pairs)
        return np.column_stack([e, controls]), blocks, missing, controls
    return apply

def features(evidence, blocks, pairlist, custom, variant, dataset):
    return np.column_stack([evidence] + [blocks[k] for k in 'BTS' if k in variant])

def missing_for(missing, variant, dataset):
    keys = [k for k in 'BTS' if k in variant]
    return np.logical_or.reduce([missing[k] for k in keys]) if keys else np.zeros(len(missing['B']), dtype=bool)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('cth','ait'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repetitions', type=int, default=100)
    args=parser.parse_args()
    names=['E','B','S','BS'] if args.dataset == 'cth' else ['E','B','S','T','BS','BT','ST','BST']
    opt.ARM_SPEC={name: {'s':'none', 'hard_negative_multiplier':1.0} for name in names}
    opt.ARM_COMPLEXITY={name: len(name) if name!='E' else 0 for name in names}
    opt.core.make_features=feature_map
    opt.s_features=features
    opt.missing_for=missing_for
    opt.categorical_sequences=lambda rows: ([], {})
    opt.run(args.dataset,args.out,args.repetitions)
if __name__=='__main__': main()
