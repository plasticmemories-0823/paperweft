"""Unit controls independent of any fitted weights or paper labels."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from paperweft.corpus import NER
from paperweft.spans import describe

from . import graph as mg
from .reader import Tether, neighbors, objective, optimizer


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=12)
        self.emb = nn.Embedding(500, 12)

    def forward(self, *, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids) * attention_mask[:, :, None])


def sample():
    words = [["a", "b", "c", "d", "e"], ["one"], ["x", "y", "z"]]
    doc = {"doc_id": "unseen", "sentences": words}
    rows = [[(110, 111), (112,), (113,), (114,), (115,)], [(303,)], [(130,), (131,), (132,)]]
    marks = [
        [(0, 0, NER[0]), (0, 1, NER[2]), (0, 0, NER[3]), (1, 2, NER[5]), (2, 2, NER[4])],
        [(5, 5, NER[4])],
        [(6, 6, NER[7]), (8, 8, NER[9]), (7, 7, NER[6])],
    ]
    return doc, rows, marks


def cpu(gs, b):
    return tuple(torch.as_tensor(a) for a in mg.arrays(gs, b))


class Pack(unittest.TestCase):
    def test_global_and_labels(self):
        d, r, m = sample()
        pairs, feat, _ = describe(m)
        self.assertEqual(len(pairs), 10)
        labels = np.arange(len(pairs), dtype=np.int32)
        a, stats = mg.article(d, r, m, labels, feat)
        b, _ = mg.article(d, r, m, labels[::-1], feat)
        self.assertEqual(stats["edges"], 10)
        self.assertEqual(stats["graphs"], 2)
        self.assertEqual([q.offset for q in a], [0, 7])
        for x, y in zip(a, b, strict=True):
            for k in ("ids", "edges", "nodes"):
                np.testing.assert_array_equal(getattr(x, k), getattr(y, k))
            for op, cl, st, en, bits, w in x.nodes:
                self.assertTrue(op < st <= en < cl)
                self.assertEqual(x.ids[op], mg.marker(int(bits), False))
                self.assertEqual(x.ids[cl], mg.marker(int(bits), True))
        x = a[0]
        self.assertEqual(int(x.ids[x.nodes[0, 0]]), 21)
        self.assertEqual(x.edges[0, :2].tolist(), [0, 0])
        self.assertEqual(x.ids[x.nodes[0, 3]], 111)
        self.assertEqual(a[1].ids[a[1].nodes[0, 2]], 130)
        np.testing.assert_array_equal(np.concatenate([q.labels for q in a]), labels)
        with self.assertRaises(ValueError):
            mg.article(d, r, m, labels, feat[::-1])
        with self.assertRaises(ValueError):
            mg.article(d, r, m, labels[:-1])
        with self.assertRaises(ValueError):
            mg.article(dict(d, ner=[]), r, m)
        with self.assertRaises(ValueError):
            mg.article(d, r, m, np.full(len(pairs), -2))

    def test_long_sentence(self):
        n = 720
        d = {"doc_id": "long", "sentences": [["w"] * n]}
        r = [[(111 + k % 100,) for k in range(n)]]
        spans = [[(0, 0, NER[0]), (153, 481, NER[1]), (719, 719, NER[7])]]
        gs, seen = mg.article(d, r, spans)
        self.assertEqual(seen["shortened"], 1)
        self.assertEqual(len(gs[0].ids), 512)
        self.assertEqual(seen["edges"], 3)
        for item, (a, b, _) in zip(gs[0].nodes, spans[0], strict=True):
            np.testing.assert_array_equal(gs[0].ids[item[2:4]], [111 + a % 100, 111 + b % 100])
        gs, seen = mg.article(d, r, [[(k, k, NER[1]) for k in range(201)]])
        self.assertEqual(len(gs), 0)
        self.assertGreater(seen["uncovered"], 7000)

    def test_padding_and_no_edge_split(self):
        gs, _ = mg.article(*sample())
        order = mg.schedule(gs, slots=2, pieces=32, edges=2)
        self.assertEqual(sorted(k for batch in order for k in batch), [0, 1])
        self.assertEqual(len(order), 2)
        ids, nodes, edges, labels = mg.arrays(gs, [1, 0])
        self.assertEqual(ids.shape[1] % 8, 0)
        self.assertTrue(np.all(nodes[edges[:, 0], 0] == nodes[edges[:, 1], 0]))
        self.assertTrue(np.all(labels == -1))


class Signals(unittest.TestCase):
    def test_against_independent_loop(self):
        torch.manual_seed(938)
        rel = torch.tensor([[0, 0], [0, 2], [1, 2], [3, 3], [1, 4], [2, 3], [5, 5]])
        v = torch.randn(len(rel), 2, 5)
        g = torch.randn(len(rel), 2, 1)
        z = neighbors(v, g, rel, 6)
        expected = []
        for j, row in enumerate(rel):
            both = []
            for u in row:
                msgs = [
                    (v[k, h], torch.sigmoid(g[k, h]))
                    for k in range(len(rel))
                    for h in range(2)
                    if j != k and rel[k, h] == u
                ]
                both.append(
                    sum((value * w for value, w in msgs), torch.zeros(5))
                    / (1 + sum(w for _, w in msgs))
                )
            expected.append(torch.cat(both))
        torch.testing.assert_close(z, torch.stack(expected), atol=1e-6, rtol=1e-6)
        self.assertEqual(z[-1].abs().max(), 0.0)
        v1 = v.clone()
        v1[0] += 10
        z1 = neighbors(v1, g, rel, 6)
        torch.testing.assert_close(z1[0], z[0], atol=2e-6, rtol=2e-6)
        self.assertGreater(float((z1[1] - z[1]).norm()), 0.1)

    def test_edge_order_permutation_and_separation(self):
        torch.manual_seed(473)
        net = Tether(Tiny()).eval()
        gs, _ = mg.article(*sample())
        with torch.no_grad():
            batch = cpu(gs, [0, 1])
            out = net(*batch[:3])[0]
            first = net(*cpu(gs, [0])[:3])[0]
            torch.testing.assert_close(first, out[: len(first)], atol=3e-6, rtol=3e-6)
            permutation = torch.randperm(len(out))
            rev = net(batch[0], batch[1], batch[2][permutation])[0]
            torch.testing.assert_close(rev, out[permutation], atol=3e-6, rtol=3e-6)
            h = net.features(net.encoder.emb(batch[0]), batch[1], batch[2])
            quiet = net.score_edges(h, batch[2], len(batch[1]), message=False)[0]
            h[0] += 15.0
            other = net.score_edges(h, batch[2], len(batch[1]), message=False)[0]
            torch.testing.assert_close(other[1:], quiet[1:])
            self.assertGreater(float((out - quiet).norm()), 1e-4)

    def test_mask_and_gradients(self):
        torch.manual_seed(98)
        net = Tether(Tiny()).train()
        gs, _ = mg.article(*sample())
        args = cpu(gs, [0, 1])
        opt = optimizer(net, torch.device("cpu"))
        out = net(*args[:3])
        zero = objective(out, args[3])
        self.assertEqual(zero.item(), 0.0)
        zero.backward()
        self.assertTrue(all(v.grad is None or v.grad.abs().max() == 0 for v in net.parameters()))
        opt.zero_grad(set_to_none=True)
        y = args[3].clone()
        y[:5] = torch.arange(5)
        out = net(*args[:3])
        loss = objective(out, y)
        alt = [z.clone().detach() for z in out]
        for z in alt:
            z[5:] += 300 * torch.randn_like(z[5:])
        self.assertEqual(objective(alt, y).item(), loss.item())
        loss.backward()
        for p in (net.encoder.emb.weight, net.early.weight, net.message.weight, net.gain.weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0)
        opt.step()
