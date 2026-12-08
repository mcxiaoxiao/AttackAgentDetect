import numpy as np
from research.experiments.bst_redesign_20261123.features import make_features


def test_open_symbols_and_missing_timing():
    rows = [
        {'commands': ['newA', 'newB', 'newA', 'newB'], 'actions': ['x', 'y', 'x', 'y'], 'timestamps': [None]*4},
        {'commands': ['newA', 'newB', 'newA', 'newB'], 'actions': ['x', 'y', 'x', 'y'], 'timestamps': [None]*4},
        {'commands': ['newC', 'newD', 'newC', 'newD'], 'actions': ['z', 'w', 'z', 'w'], 'timestamps': [None]*4},
    ]
    _, blocks, missing, _ = make_features(rows, [0, 1], 2)([(0, 1, 0), (0, 2, 0)])
    assert np.allclose(blocks['B'][:, -1], [1.0, 0.0])
    assert not missing['B'].any()
    assert missing['T'].all()
    assert np.isfinite(blocks['B']).all()
