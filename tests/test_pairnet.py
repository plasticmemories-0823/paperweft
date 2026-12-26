"""Synthetic invariants for the directed link reader. No task files are read."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from paperweft.links import key_for
from paperweft.links_features import design
from paperweft.spans import COLUMN, describe, gather, training_rows
from paperweft.windows import pack


def fixture():
    words = ["exp", "model-A", "vs", "baseline", "use", "data", "B"]
    sentences = [words[:4], words[4:]]
    labels = [
        [[0, 0, "Task"], [1, 1, "MLModel"], [1, 1, "Method"], [3, 3, "MLModelGeneric"]],
        [[5, 6, "Dataset"], [4, 4, "Method"]],
    ]
    links = [
        [[1, 1, 0, 0, "usedFor"], [3, 3, 1, 1, "isComparedTo"]],
        [[4, 4, 5, 6, "appliedTo"]],
    ]
    doc = {"doc_id": "abc", "sentences": sentences, "ner": labels, "relations": links}
    return doc, {v: (800 + i * 2, 801 + i * 2) for i, v in enumerate(words)}


class Tables(unittest.TestCase):
    def test_pair_design(self):
        doc, _ = fixture()
        groups = doc["ner"]
        pairs, rows, y = describe(groups, relations=doc["relations"])
        self.assertEqual(pairs, design(doc["sentences"], groups, rich=True)[0])
        self.assertEqual(rows.shape, (5, 8))
        self.assertEqual(
            y.tolist(),
            [
                COLUMN[key_for((1, 1), (0, 0), "usedFor")],
                0,
                0,
                COLUMN[key_for((3, 3), (1, 1), "isComparedTo")],
                COLUMN[key_for((4, 4), (5, 6), "appliedTo")],
            ],
        )
        pp, rr, yy = describe(groups)
        self.assertEqual(pp, pairs)
        np.testing.assert_array_equal(rr, rows)
        self.assertEqual(len(yy), 0)
        self.assertEqual(describe([[], []])[1].shape, (0, 8))

    def test_two_docs_two_views(self):
        doc, vocab = fixture()
        for shift in (0, 3, 8):
            docs = [doc, doc]
            b = pack(docs, vocab, labelled=True, length=20, margin=2, shift=shift)
            rows = training_rows(docs, b)
            aligned = gather(rows, list(reversed(range(len(b.ids)))))
            self.assertEqual(aligned.shape[1], 10)
            self.assertGreater(len(aligned), 2)
            for w, *row in aligned:
                pos = b.position[len(b.ids) - 1 - w]
                first, last, first2, last2 = row[:4]
                orig = pos[[first, last, first2, last2]]
                self.assertTrue((orig >= 0).all())
                self.assertTrue((orig // 7 == orig[0] // 7).all())
                self.assertTrue(all(orig % 7 < 4) or all(orig % 7 >= 4))

    def test_bad_labels(self):
        doc, vocab = fixture()
        b = pack([doc], vocab, labelled=True, length=20, margin=2)
        with self.assertRaises(ValueError):
            describe(doc["ner"], relations=[[]])
        with self.assertRaises(ValueError):
            training_rows([doc, doc], b)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class Neural(unittest.TestCase):
    def test_gap_context_and_reload(self):
        import torch

        from paperweft.pairnet import (
            CONTEXT,
            SIZE,
            GapReader,
            PairNet,
            estimate,
            restore_head,
        )

        torch.set_num_threads(1)
        torch.manual_seed(532)
        reader = GapReader().eval()
        words = torch.randn(1, 50, SIZE, requires_grad=True)
        indices = torch.zeros(3, dtype=torch.long)
        left = torch.tensor([0, 6, 1])
        right = torch.tensor([1, 5, 49])
        spans = torch.randn(3, CONTEXT)
        result = reader(words, indices, left, right, spans, spans)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(result[:2].abs().sum().item(), 0)
        result[2, 0].backward()
        grad = words.grad[0].abs().sum(-1)
        self.assertEqual(int((grad > 0).sum()), 32)
        self.assertTrue(grad[2] > 0 and grad[48] > 0)
        self.assertEqual(grad[1].item() + grad[49].item(), 0)
        net = PairNet(None, hidden_size=32, gap=True).eval()
        matrix = words[0].detach().numpy()
        pairs = np.array([[0, 1, 49, 49, 1, 4, 1, 2]], dtype=np.int64)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.safetensors"
            net.save(path)
            np.testing.assert_array_equal(
                estimate(net, matrix, pairs),
                estimate(restore_head(path), matrix, pairs),
            )

    def test_train_roundtrip(self):
        import torch
        from safetensors.torch import load_file
        from transformers import ModernBertConfig, ModernBertModel

        from paperweft.pairnet import PairNet, estimate, read, restore_head
        from paperweft.reader import Tagger
        from study.fit_pairnet import build_opt, step

        torch.manual_seed(416)
        torch.set_num_threads(1)
        cfg = ModernBertConfig(
            vocab_size=50368,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=48,
            local_attention=16,
        )
        cfg._attn_implementation = "sdpa"
        net = PairNet(Tagger(ModernBertModel(cfg)))
        doc, vocab = fixture()
        docs = [doc]
        view = pack(docs, vocab, length=32, margin=3, labelled=True)
        blank = pack(docs, vocab, length=32, margin=3)
        rows = training_rows(docs, view)
        optimizer = build_opt(net, torch.device("cpu"), 1e-4, 2e-3)
        old, latent = read(net, blank, 1)
        net.train()
        loss, n = step(net, optimizer, view, rows, np.array([0]), 0.6, 1.0)
        self.assertGreater(loss, 0)
        self.assertEqual(n, 5)
        new, vectors = read(net, blank, 1)
        self.assertGreater(float(np.max(np.abs(new - old))), 1.0e-5)
        self.assertGreater(float(np.max(np.abs(latent - vectors))), 1.0e-5)
        _, fields, _ = describe(doc["ner"])
        probs = estimate(net, vectors, fields)
        self.assertEqual(probs.shape, (n, len(COLUMN)))
        np.testing.assert_allclose(probs.sum(1), 1, atol=2.0e-6)
        self.assertEqual(len(estimate(net, vectors, fields[:0])), 0)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "net.safetensors"
            net.save(path)
            other = PairNet(Tagger(ModernBertModel(cfg)))
            other.load_state_dict(load_file(str(path)), strict=True)
            scores, other_vectors = read(other, blank, 1)
            np.testing.assert_array_equal(scores, new)
            np.testing.assert_array_equal(probs, estimate(other, other_vectors, fields))
            np.testing.assert_array_equal(
                probs, estimate(restore_head(path), vectors, fields)
            )
