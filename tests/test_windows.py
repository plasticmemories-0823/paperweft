"""Alignment, document boundaries, window conservation and tagger smoke checks."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from paperweft.corpus import NER
from paperweft.windows import CLS, PAD, SEP, Pack, asset, pack, windows

HAS_READER = all(
    importlib.util.find_spec(k) for k in ("torch", "safetensors", "transformers")
)


def examples():
    vocab = {"A": (7,), "E": (8, 9), "M": tuple(range(17, 57)), "": (22,)}
    docs = [
        {
            "doc_id": "first",
            "sentences": [["A", "A", "E", "M"], [], ["E", "A", ""]],
            "ner": [[[0, 2, "Dataset"], [2, 3, "MLModel"]], [], [[4, 4, "Task"]]],
        },
        {"doc_id": "second", "sentences": [["A", "A", "E"]], "ner": [[[0, 2, "URL"]]]},
    ]
    return docs, vocab


class TestWindows(unittest.TestCase):
    def test_no_labels_read(self):
        docs, vocab = examples()
        for d in docs:
            del d["ner"]
        q = pack(docs, vocab, length=24, margin=4)
        self.assertFalse(q.target.any())
        self.assertEqual(q.size, 10)
        self.assertEqual((q.ids == CLS).sum(), len(q.ids))
        self.assertEqual([7, 7, 8, 9, SEP], q.ids[-1, 1:6].tolist())
        self.assertTrue(np.all(q.ids[-1, 6:] == PAD))

    def test_offsets_and_supervision(self):
        docs, vocab = examples()
        for shift in range(14):
            q = pack(docs, vocab, labelled=True, length=24, margin=4, shift=shift)
            valid = q.position >= 0
            np.testing.assert_array_equal(q.position[valid], np.arange(10))
            # Last doc starts at global output 7. Its entity indices start at 0.
            m = q.target[valid]
            self.assertEqual(int(m[7]), 1025 << NER.index("URL"))
            self.assertEqual(
                int(m[2]), (1 << NER.index("Dataset")) | (1025 << NER.index("MLModel"))
            )
            self.assertEqual(int(m[4]), 1025 << NER.index("Task"))
            a = np.take_along_axis(q.ids, q.first, axis=1)[valid]
            b = np.take_along_axis(q.ids, q.last, axis=1)[valid]
            self.assertEqual(a.tolist(), [7, 7, 8, 17, 8, 7, 22, 7, 7, 8])
            self.assertEqual(b.tolist(), [7, 7, 9, 56, 9, 7, 22, 7, 7, 9])

    def test_irregular_sentences(self):
        g = np.random.default_rng(20)
        vocab = {str(i): tuple(range(i + 1, i + 1 + i % 40 + 1)) for i in range(80)}
        for _ in range(48):
            text = [
                [str(x) for x in g.integers(0, 80, size=int(g.integers(0, 40)))]
                for _ in range(6)
            ]
            z = [w for s in text for w in s]
            chunks = windows(text, vocab, 64, 10, shift=int(g.integers(0, 42)))
            found = []
            for ids, first, last, start, stop in chunks:
                self.assertLessEqual(len(ids), 64)
                self.assertEqual(len(found), start)
                for j, a, b in zip(range(start, stop), first, last, strict=True):
                    self.assertEqual(tuple(ids[a : b + 1]), vocab[z[j]])
                    found.append(z[j])
            self.assertEqual(z, found)

    def test_bad_tables(self):
        docs, vocab = examples()
        for length, margin in ((12, 0), (32, -1), (64, 29)):
            with self.assertRaises(ValueError):
                pack(docs, vocab, length=length, margin=margin)
        with self.assertRaises(ValueError):
            pack([{"sentences": [[]]}], vocab)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "input.npz"
            q = pack(docs, vocab, length=24, margin=4)
            q.save(out)
            copy = Pack.load(out)
            np.testing.assert_array_equal(q.ids, copy.ids)
            with self.assertRaises(FileExistsError):
                q.save(out)
            copy.position[0, 1] = 0
            with self.assertRaises(ValueError):
                copy.check()
            (Path(tmp) / "config.json").write_text("{}", encoding="utf8")
            with self.assertRaises(ValueError):
                asset(tmp, "config.json")


@unittest.skipUnless(HAS_READER, "Install optional transformer training packages")
class TestReader(unittest.TestCase):
    def test_tiny_train_reload_and_score(self):
        import torch
        from safetensors.torch import load_file
        from transformers import ModernBertConfig, ModernBertModel

        from paperweft.reader import Tagger, emissions
        from study.fit_reader import optimizer, rate, step, validate

        torch.set_num_threads(1)
        torch.manual_seed(40)
        cfg = ModernBertConfig(
            vocab_size=50368,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=64,
            local_attention=16,
        )
        cfg._attn_implementation = "sdpa"
        net = Tagger(ModernBertModel(cfg))
        docs, vocab = examples()
        train = pack(docs, vocab, labelled=True, length=24, margin=4)
        predict = pack(docs, vocab, length=24, margin=4)
        dev = torch.device("cpu")
        opt = optimizer(net, dev, 1e-4, 1e-3)
        before = emissions(net, predict, size=1)
        self.assertEqual(before.shape, (10, 20))
        net.train()
        loss, n = step(net, opt, train, np.arange(len(train.ids)), dev, rate(0, 4))
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(n, 10)
        after = emissions(net, predict, size=1)
        self.assertGreater(np.max(np.abs(before - after)), 1e-5)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.safetensors"
            net.snapshot(p)
            restored = Tagger(ModernBertModel(cfg))
            restored.load_state_dict(load_file(p))
            np.testing.assert_array_equal(after, emissions(restored, predict, size=1))
        metric = validate(docs, after)
        self.assertEqual(metric["partial"]["gold"], 4)

    def test_unscored_context_has_no_gradient(self):
        import torch
        from torch import nn

        from paperweft.reader import Tagger

        core = nn.Identity()
        core.config = type("Config", (), {"hidden_size": 1})()
        net = Tagger(core)
        logits = torch.zeros((1, 2, 20), requires_grad=True)
        mask = torch.tensor([[True, False]])
        net.objective(logits, torch.tensor([[3, 0]]), mask).backward()
        self.assertTrue((logits.grad[0, 0, :2] < 0).all())
        self.assertTrue((logits.grad[0, 0, 2:] > 0).all())
        self.assertTrue((logits.grad[0, 1] == 0).all())
