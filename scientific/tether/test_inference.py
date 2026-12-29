"""Synthetic end-to-end checks that the new reader enters only the wide graph."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from paperweft.corpus import NER
from paperweft.spans import describe
from paperweft.stack import SIZE, Context

from . import inference as e
from .reader import Tether
from .test_graph import Tiny


def table(k, n=1):
    x = np.zeros((n, len(e.CODES)), np.float32)
    x[:, k] = 1.0
    return x


def docs():
    return {"doc_id": "synthetic", "sentences": [["a", "b", "c"], ["d", "e"]]}


def features():
    # The first sentence contains the larger graph. A sort by width changes batch order.
    nodes = [[[0, 0, NER[0]], [1, 1, NER[3]], [2, 2, NER[5]]], [[3, 3, NER[1]], [4, 4, NER[5]]]]
    words = [[(105, 106, 107, 108), (109, 110), (111,)], [(112,), (113,)]]
    return nodes, words


class Votes(unittest.TestCase):
    def test_order_mask_overflow_and_repeated_rows(self):
        mentions, words = features()
        gs, stats = e.graph.article(docs(), words, mentions)
        pairs, _, _ = describe(mentions)
        self.assertEqual(stats["pairs"], 4)

        def vote(ids, nodes, edges):
            # Use each packed graph's first marker position as a lexical lookup.
            values = table(1, len(edges))
            for j, (u, _, *_) in enumerate(edges):
                batch, _, _, first, *_ = nodes[u]
                if ids[batch, first] >= 112:
                    values[j] = table(2)[0]
            return values

        with patch.object(e.graph, "schedule", return_value=[[1, 0]]):
            v, m = e.scatter(gs, 4, vote)
        self.assertEqual(v.argmax(1).tolist(), [1, 1, 1, 2])
        self.assertTrue(m.all())
        self.assertEqual(e.coverage(pairs, m), [])
        v, m = e.scatter(gs[1:], 4, vote)
        self.assertEqual(e.coverage(pairs, m), [{"sentence": 0, "first": 0, "pairs": 3}])
        old = table(7, 4)
        post = e.mix_wide(old, v, m)
        np.testing.assert_array_equal(old[:3], post[:3])
        np.testing.assert_array_equal(old, table(7, 4))
        np.testing.assert_allclose(post[3], (table(7)[0] * 2 + table(2)[0]) / 3)
        m[0] = True
        with self.assertRaises(ValueError):
            e.coverage(pairs, m)
        for sequence in ([[1, 1]], [[0]]):
            with (
                patch.object(e.graph, "schedule", return_value=sequence),
                self.assertRaises(ValueError),
            ):
                e.scatter(gs, 4, vote)
        gs[0].labels[0] = 1
        with self.assertRaises(ValueError):
            e.scatter(gs, 4, vote)

    def test_invalid_probabilities(self):
        original = table(2, 2)
        keep = np.array([True, False])
        for bad in (
            table(1, 2),
            table(1, 2)[:1],
            np.full_like(original, np.nan),
            table(1, 2).astype(np.float64),
            original * 0,
        ):
            with self.assertRaises(ValueError):
                e.mix_wide(original, bad, keep)
        z = np.zeros_like(original)
        np.testing.assert_array_equal(original, e.mix_wide(original, z, ~np.ones(2, bool)))

    def test_real_voter_with_small_encoder(self):
        model = Tether(Tiny())
        net = e.Predictor(model, "cpu", lambda: None)
        self.assertFalse(model.training)
        nodes, words = features()
        doc = docs()
        pairs, raw, _ = describe(nodes)
        wide = SimpleNamespace(proposals=nodes, pairs=pairs, features=raw)
        mapping = {
            w: encoded
            for sentence, enc in zip(doc["sentences"], words, strict=True)
            for w, encoded in zip(sentence, enc, strict=True)
        }
        with patch.object(e, "vocabulary", return_value=mapping):
            values, mask, missing = e.vote(doc, wide, None, net)
            self.assertEqual(missing, [])
            self.assertTrue(mask.all())
            np.testing.assert_allclose(values.sum(axis=1), 1, atol=3e-6)
            wide.features = raw[::-1]
            with self.assertRaises(ValueError):
                e.vote(doc, wide, None, net)
            with self.assertRaises(ValueError):
                e.vote(dict(doc, ner=[]), wide, None, net)

    def test_zero_pairs(self):
        values, mask = e.scatter([], 0, lambda *_: self.fail("No inference on empty graphs"))
        self.assertEqual(e.coverage([], mask), [])
        self.assertEqual(e.mix_wide(values, values, mask).shape, (0, 39))

    def test_synthetic_dual_recipe(self):
        # Real chart, both decoders, compatible directed votes and a single tree call per graph.
        class ToyForest:
            heads = ((1, None, None), (2, None, None))

            def __init__(self):
                self.calls = 0

            def score_matrix(self, sentences, nodes):
                self.calls += 1
                pairs = describe(nodes)[0]
                return pairs, np.zeros((len(pairs), 2), np.float32)

        spec = json.loads(
            (Path(__file__).resolve().parents[2] / "docs/results/ere-recipe.json").read_bytes()
        )
        d = docs()
        nodes, _ = features()
        words = np.zeros((5, 20), np.float32)
        for per_sentence in nodes:
            for start, end, label in per_sentence:
                words[start : end + 1, NER.index(label)] = 1.0

        forest = ToyForest()
        latent = np.zeros((5, SIZE), np.float32)
        contexts = [Context(net, words, (latent, latent)) for net in (1, 2)]
        calls = []

        def estimate(net, vectors, rows):
            calls.append(net)
            return table(0, len(rows)) * 0.55 + table(2, len(rows)) * 0.45

        readers = []

        def voter(doc, wide):
            readers.append(wide.proposals)
            return table(1, len(wide.pairs)), np.ones(len(wide.pairs), bool), []

        with (
            patch("paperweft.stack.estimate", side_effect=estimate),
            patch.object(e, "estimate", side_effect=estimate),
        ):
            rows = list(
                e.decode_block([d], words, words, forest, contexts, spec, voter, lambda: None)
            )
        systems, stats = rows[0]
        self.assertEqual(readers, [nodes])
        self.assertEqual(stats["changed"], 4)
        self.assertEqual(calls, [1, 1, 2, 2] * 2)
        self.assertEqual(forest.calls, 2)
        self.assertNotEqual(
            systems["original"]["predicted_rel"], systems["tether_wide"]["predicted_rel"]
        )
        self.assertEqual(systems["residual"]["predicted_rel"], systems["tether"]["predicted_rel"])

    def test_bad_context_never_reaches_reader(self):
        words = np.zeros((5, 20), np.float32)
        latent = np.zeros((5, SIZE), np.float32)
        ctx = Context(1, words, (latent,))
        for doc, readers in (
            (dict(docs(), ner=[]), [ctx, ctx]),
            (docs(), [ctx, ctx]),
            (docs(), [ctx]),
        ):
            with self.assertRaises(ValueError):
                list(e.decode_block([doc], words, words, None, readers, {}, None, lambda: None))
