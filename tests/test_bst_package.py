import unittest

import numpy as np

from attackagent import BST_DIMENSIONS, BST_SCHEMA_VERSION, extract_bst
from attackagent.fingerprint_v2 import fingerprint_matrix


class BSTPackageTests(unittest.TestCase):
    def setUp(self):
        self.commands = ["ls", "cat", "pwd", "ls", "cat", "pwd", "ls", "cat"]
        self.times = [0.0, 0.2, 0.4, 1.2, 1.6, 2.0, 3.0, 5.0]
        self.durations = [0.1] * len(self.commands)

    def test_default_prefix_and_opt_in_project_legacy_measurements(self):
        base = extract_bst(
            self.commands, timestamps=self.times, durations=self.durations
        )
        all_columns = extract_bst(
            self.commands,
            timestamps=self.times,
            durations=self.durations,
            extra_dimensions="all",
        )
        expected, _ = fingerprint_matrix(
            self.commands, timestamps=self.times, durations=self.durations
        )
        all_ids = set()
        for block in "BST":
            dims = [dim for dim in BST_DIMENSIONS if dim.id.startswith(block)]
            scalar_dims = [dim for dim in dims if dim.representation == "window_scalar"]
            active = tuple(dim.id for dim in scalar_dims if dim.enabled_by_default)
            self.assertTrue(active)
            self.assertEqual(base.columns[block], active)
            self.assertEqual(
                active, tuple(f"{block}{i + 1}" for i in range(len(active)))
            )
            self.assertEqual(
                all_columns.columns[block], tuple(dim.id for dim in scalar_dims)
            )
            self.assertEqual(len(dims), {"B": 9, "S": 14, "T": 10}[block])
            for col, dim in enumerate(scalar_dims):
                self.assertNotIn(dim.id, all_ids)
                all_ids.add(dim.id)
                np.testing.assert_array_equal(
                    all_columns.blocks[block][:, col],
                    expected[block][:, int(dim.legacy_id[1:]) - 1],
                )
            np.testing.assert_array_equal(
                base.blocks[block], all_columns.blocks[block][:, : len(active)]
            )

    def test_extra_id_does_not_change_default_column_positions(self):
        extras = [dim.id for dim in BST_DIMENSIONS if not dim.enabled_by_default]
        self.assertTrue(extras)
        result = extract_bst(
            self.commands, extra_dimensions=[extras[-1], extras[0], extras[-1]]
        )
        default = extract_bst(self.commands)
        for block in "BST":
            prefix = default.columns[block]
            self.assertEqual(result.columns[block][: len(prefix)], prefix)
        self.assertIn(extras[-1], result.columns[extras[-1][0]])
        self.assertTrue(np.isnan(result.blocks["T"]).all())
        self.assertEqual(result.schema_version, BST_SCHEMA_VERSION)
        self.assertIsNone(extract_bst(["ls"]).blocks)
        with self.assertRaisesRegex(ValueError, "Unknown.*dimension IDs"):
            extract_bst(self.commands, extra_dimensions="S99")
