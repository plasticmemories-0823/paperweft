"""Synthetic tests for held-out training, span selection and packaging."""

from __future__ import annotations

import itertools
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from paperweft.corpus import NER
from paperweft.mentions import NER_LIMITS, entities
from paperweft.tag import decode as token_runs
from scientific.anchor import apply, load
from scientific.anchor.features import (
    POOLED,
    RAW,
    Table,
    intervals,
    neighborhoods,
    proposals,
)
from scientific.anchor.folds import COUNT, RECIPES, sha, write
from scientific.anchor.policy import decode, options, schedule
from scientific.anchor.train import fit_heads, fold_arrays, save, targets


class Certain:
    """Use constant posteriors to isolate routing from the fitted heads."""

    @staticmethod
    def probabilities(table):
        return np.full((len(table.spans), 2), 0.94)


class Tests(unittest.TestCase):
    def test_reader_partition(self):
        rng = np.random.default_rng(112)
        lengths = [4, 0, 5, 1]
        starts = np.cumsum([0, *lengths])
        sid = np.repeat(np.arange(len(lengths)), lengths)
        for _ in range(25):
            arr = rng.random((sum(lengths), 20), dtype=np.float32) ** 3
            parts = [arr[x:y] for x, y in itertools.pairwise(starts)]
            for cut, begin, retain in POOLED + (RAW,):
                raw = token_runs(parts, cut, begin)
                reference = sorted(
                    (s, a, b, NER.index(k))
                    for s, sent in enumerate(raw)
                    for a, b, k in sent
                    if cut == retain or float(arr[a : b + 1, NER.index(k)].max()) >= retain
                )
                observed = sorted(proposals(arr, sid, (cut, begin, retain)))
                self.assertEqual(reference, observed)

    def test_anchor_counts_one_fragment_and_first_tie(self):
        p = np.zeros((4, 20))
        p[:, 2] = [0.1, 0.2, 0.9, 0.9]
        spans = [(0, 0, 1, 2), (0, 2, 3, 2), (0, 2, 3, 3), (0, 0, 3, 2), (0, 3, 3, 2)]
        self.assertEqual(
            targets(spans, p, [[[0, 3, NER[2]]]]).tolist(),
            [[0, 0], [1, 0], [0, 0], [1, 1], [0, 0]],
        )

    def test_sweep_and_schedule_match_brute_force(self):
        rng = random.Random(2013)
        universe = [
            (s, a, b, k) for s in range(2) for a in range(5) for b in range(a, 5) for k in range(2)
        ]
        for _ in range(90):
            spans = rng.sample(universe, rng.randint(1, 9))

            def meet(i, j, spans=spans):
                s, a, b, k = spans[i]
                t, x, y, h = spans[j]
                return s == t and k == h and a <= y and x <= b

            ix = range(len(spans))
            self.assertEqual(
                {i: sorted(values) for i, values in neighborhoods(spans)},
                {i: [j for j in ix if meet(i, j)] for i in ix},
            )
            weights = np.asarray([rng.randint(-4, 9) for i in ix], float)
            pick = schedule(intervals(spans), weights)

            def valid(xs):
                return not any(meet(i, j) for i, j in itertools.combinations(xs, 2))

            self.assertTrue(valid(np.flatnonzero(pick)))
            best = max(
                sum(weights[i] for i in subset)
                for count in range(len(spans) + 1)
                for subset in itertools.combinations(ix, count)
                if valid(subset)
            )
            self.assertEqual(best, weights[pick].sum())

    def test_disagreement_and_verified_edits(self):
        spans = [
            (0, 0, 2, 0),
            (0, 1, 2, 0),
            (0, 0, 0, 0),
            (0, 1, 4, 0),
            (0, 4, 4, 0),
            (0, 5, 5, 0),
            (0, 1, 3, 1),
        ]
        old = np.array([True, False, False, False, True, False, False])
        names = ("first_peak", "second_peak", "sci_peak", "vote4", "vote5", "vote6")
        x = np.full((len(spans), 6), 0.40)
        x[:, 3:] = 1.0
        peak = np.array([0.52, 0.52, 0.25, 0.52, 0.38, 0.35, 0.40])
        p = np.zeros((6, 20))
        p[:, 0] = [0.25, 0.52, 0.32, 0.1, 0.38, 0.35]
        t = Table(spans, intervals(spans), old, peak, np.ones(len(spans)), x, names)
        data = options(t, p)
        self.assertEqual(data.owner.tolist(), [0, 0, -2, -2, 4, -1, -1])
        post = np.array(
            [
                [0.64, 0.1],
                [0.69, 0.6],
                [0.99, 0.99],
                [1.0, 1.0],
                [0.35, 0.17],
                [0.62, 0.52],
                [0.52, 0.44],
            ]
        )
        picked, stats = decode(data, post)
        self.assertEqual(np.flatnonzero(picked).tolist(), [1, 5, 6])
        self.assertEqual((stats["deleted"], stats["substituted"], stats["added"]), (1, 1, 2))
        data.raw[4] = [0.01, 0.15, 0.98]
        self.assertTrue(decode(data, post)[0][4])
        data.raw[4] = [0.61, 0.57, 0.19]
        post[4] = [0.1, 0.1]
        self.assertTrue(decode(data, post)[0][4])
        post[1] = [0.8, 0.11]
        self.assertEqual(np.flatnonzero(decode(data, post)[0]).tolist(), [0, 4, 5, 6])
        post[1, 0] = np.nan
        with self.assertRaises(ValueError):
            decode(data, post)

    def test_nested_entities_and_document_offsets(self):
        docs = [
            {"doc_id": "alpha", "sentences": [["Atlas", "model"], [], ["sample"]]},
            {"doc_id": "beta", "sentences": [["Atlas"], [], []]},
        ]
        x = np.zeros((4, 20), dtype=np.float32)
        x[:2, 3] = (0.91, 0.6)
        x[1, 4] = 0.78
        x[2, 8] = 0.87
        control = list(entities(docs, x, NER_LIMITS))
        rows = apply(docs, [x.copy() for _ in range(3)], Certain())
        self.assertEqual([a for a, _, _ in rows], control)
        self.assertEqual(
            rows[0][1]["predicted_ner"],
            [[[0, 1, "MLModel"], [1, 1, "MLModelGeneric"]], [], [[2, 2, "Task"]]],
        )
        self.assertEqual(rows[1][1]["predicted_ner"], [[], [], []])
        self.assertEqual(rows[1][2]["proposals"], 0)
        self.assertTrue(all(row[1]["predicted_rel"] == [[], [], []] for row in rows))

    def test_missing_unaligned_and_labelled_inputs(self):
        doc = {"doc_id": "a", "sentences": [["X"]]}
        p = np.zeros((1, 20), np.float32)
        for bad in (
            [p, p],
            [p, p, p[:0]],
            [p, p, p.astype(float)],
            [p, p, p + 2],
            [p, p, p + np.nan],
        ):
            with self.assertRaises(ValueError):
                apply([doc], bad, Certain())
        for bad in ([], [dict(doc, ner=[])], [doc] * 11):
            with self.assertRaises(ValueError):
                apply(bad, [p, p, p], Certain())

    def test_cache_identity(self):
        docs = [{"doc_id": "a", "sentences": [["a", "b"]]}]
        with tempfile.TemporaryDirectory() as home:
            root = Path(home)
            for name, recipe in RECIPES.items():
                d = root / ("f0-" + name)
                d.mkdir()
                np.save(d / "omitted.npy", np.zeros((2, 20), np.float32), allow_pickle=False)
                write(
                    d / "receipt.json",
                    {
                        "reader": name,
                        "fold": 0,
                        "recipe": recipe,
                        "source": "xx",
                        "training": "yy",
                        "held_indices": [0],
                        "held_lengths": [2],
                        "n_train": COUNT - 2,
                        "total": COUNT,
                        "n_held": 2,
                        "omitted_sha256": sha(d / "omitted.npy"),
                    },
                )

            def read():
                return list(fold_arrays(root, docs, [0], 0, "yy", "xx", {}))

            self.assertEqual(len(read()), 1)
            with (root / "f0-s/omitted.npy").open("ab") as f:
                f.write(b"changed")
            with self.assertRaises(ValueError):
                read()

    def test_verified_model_roundtrip(self):
        rng = np.random.default_rng(602)
        x = rng.random((1500, 146), dtype=np.float32)
        y = np.column_stack(
            [x[:, 0] + x[:, 4] + x[:, 9] > 0.8, x[:, 0] + x[:, 4] + x[:, 9] > 1.6]
        ).astype(np.int8)
        original = fit_heads(x, y, np.ones(len(x)))
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "model"
            stamp = save(original, path, {})
            new = load(path, stamp)
            for a, b in zip(new.heads, original.heads, strict=True):
                self.assertTrue(
                    np.array_equal(a.predict(x, num_threads=1), b.predict(x, num_threads=1))
                )
            with self.assertRaises(FileExistsError):
                save(new, path, {})
            with self.assertRaises(ValueError):
                load(path, "0" * 64)
            with (path / "exact.model").open("ab") as f:
                f.write(b"changed")
            with self.assertRaises(ValueError):
                load(path, stamp)
