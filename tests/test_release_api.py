"""Library release regressions, checked with caller-visible behavior."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from attackagent import (
    BSTPairScorer,
    BSTTrace,
    TraceEvidence,
    extract_bst,
    rank_candidates,
)
from attackagent.jsonl_cli import main


class ReleaseApiTests(unittest.TestCase):
    def test_cosine_has_unit_self_similarity_and_correct_partial_overlap(self):
        query = TraceEvidence("q", "demo", "demo", ("cat", "ls"), ())
        rows = [
            TraceEvidence("a", "demo", "demo", ("cat", "ls"), ()),
            TraceEvidence("b", "demo", "demo", ("ls",), ()),
            TraceEvidence("c", "demo", "demo", (), ()),
        ]
        scores = {r.trace_id: r.score for r in rank_candidates(query, rows)}
        self.assertAlmostEqual(scores["a"], 1)
        self.assertAlmostEqual(scores["b"], 1 / np.sqrt(2))
        self.assertEqual(scores["c"], 0)
        self.assertEqual(rank_candidates(query, []), [])

    def test_export_is_strict_json_with_explicit_missing_timing(self):
        p = extract_bst(["ls", "cat", "pwd", "ls"])
        exported = json.loads(json.dumps(p.to_dict(), allow_nan=False))
        self.assertEqual(exported["columns"]["B"], ["B1", "B2", "B3", "B4"])
        self.assertEqual(len(exported["summary"]), 39)
        self.assertIsNone(exported["summary"]["T1.mean"])
        self.assertIsNone(exported["summary"]["B1.trend"])
        self.assertIsNotNone(exported["summary"]["B1.mean"])
        self.assertIn("S6", exported["signatures"])
        empty = extract_bst([]).to_dict()
        self.assertIsNone(empty["blocks"])
        self.assertEqual(set(empty["summary"].values()), {None})

    def test_invalid_input_parameters_fail_before_extraction(self):
        for kwargs in (
            {"window": 0},
            {"max_events": -1},
            {"min_window_events": 9},
            {"timestamps": [0] * 3},
            {"durations": [-1] * 4},
            {"timestamps": [float("inf")] * 4},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                extract_bst(["ls"] * 4, **kwargs)
        with self.assertRaises(TypeError):
            extract_bst("ls cat pwd ls")
        for version in ("bst-1", "bst-2", "bst-3"):
            self.assertEqual(
                extract_bst(["ls"] * 4, schema_version=version).schema_version, version
            )

    def test_cli_catalog_and_extraction_output_file(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["dimensions"]), 0)
        self.assertEqual(len(json.loads(out.getvalue())["dimensions"]), 33)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.jsonl"
            target = Path(directory) / "output.jsonl"
            source.write_text(
                json.dumps(
                    {"schema_version": 1, "trace_id": "q", "commands": ["ls"] * 4}
                )
                + "\n"
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(
                        [
                            "extract",
                            "--input",
                            str(source),
                            "--output",
                            str(target),
                            "--extra",
                            "all",
                        ]
                    ),
                    0,
                )
            value = json.loads(target.read_text())
            self.assertEqual(value["trace_id"], "q")
            self.assertEqual(len(value["signatures"]), 5)
            self.assertNotIn("NaN", target.read_text())

    def test_matched_pair_models_retain_identical_six_inputs(self):
        commands = [
            ("ls", "cat", "pwd", "ls") * 3,
            ("ls", "pwd", "cat", "ls") * 3,
            ("curl", "wget", "curl", "wget") * 3,
            ("cat", "grep", "find", "cat") * 3,
        ]
        traces = [BSTTrace(c, timestamps=tuple(range(len(c)))) for c in commands]
        pairs = [(0, 1), (1, 0), (0, 2), (0, 3), (1, 2), (2, 3)]
        labels = [1, 1, 0, 0, 0, 0]
        for timing in (False, True):
            six = BSTPairScorer(configuration="six", use_timing=timing).fit(
                traces, pairs, labels
            )
            full = BSTPairScorer(use_timing=timing).fit(traces, pairs, labels)
            a, ma = six.transform_pairs(traces, pairs)
            b, mb = full.transform_pairs(traces, pairs)
            np.testing.assert_array_equal(a, b[:, :6])
            np.testing.assert_array_equal(ma, mb)
            self.assertEqual(b.shape[1], 19 if timing else 15)
            original = full.vocabularies_[0].vocabulary_.copy()
            heldout = [BSTTrace(("newtool",) * 4), *traces]
            self.assertTrue(
                np.isfinite(full.predict_pairs(heldout, [(0, 1), (0, 2)])).all()
            )
            self.assertEqual(original, full.vocabularies_[0].vocabulary_)
            ranked = full.rank(traces[0], traces[1:])
            self.assertEqual(len(ranked), 3)
            self.assertGreaterEqual(ranked[0][1], ranked[-1][1])
            fallback = full.rank(BSTTrace(("ls",)), traces)
            self.assertTrue(all(0 <= s <= 1 for _, s in fallback))
            with self.assertRaises(ValueError):
                full.predict_pairs(traces, [(-1, 0)])
            with self.assertRaises(ValueError):
                full.predict_pairs(traces, [(0, 9)])
        with self.assertRaises(ValueError):
            BSTPairScorer().rank(traces[0], traces)
        with self.assertRaises(ValueError):
            BSTPairScorer().fit(traces, pairs, [1] * 6)


if __name__ == "__main__":
    unittest.main()
