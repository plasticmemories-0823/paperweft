"""Run the four-epoch path with a small, randomly initialized BERT encoder."""

from __future__ import annotations

import json
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from scibranch.reader import SciEncoder
from transformers import BertConfig

from paperweft.corpus import digest

from . import graph, prepare, reader, run, train
from .runtime import destination
from .test_graph import sample


class Training(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(
            device="cpu",
            out=root / "trained",
            data=root,
            base=root,
            encoder=root,
            cache=root,
            reader_source_sha256=None,
            manifest=root / "graphs.json",
        )
        self.config = BertConfig(
            hidden_size=12,
            num_hidden_layers=1,
            num_attention_heads=3,
            intermediate_size=24,
            vocab_size=500,
            max_position_embeddings=64,
        )
        self.config._attn_implementation = "sdpa"
        self.config.to_json_file(str(root / "config.json"))
        encoder = root / "encoder.safetensors"
        encoder.write_bytes(b"synthetic")
        gold, _ = graph.article(*sample(), labels=np.arange(10))
        held, _ = graph.article(*sample(), labels=[-1, 1, 0, 0, 1, 0, 0, -1, 2, 0])
        graphs = {"gold": gold * 2, "held": held}
        queue, epochs = prepare.plan(graphs)
        self.assertEqual(len(queue), 4)
        summary = {"epochs": epochs}
        self.args.manifest.write_text(json.dumps(summary), encoding="utf8")
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(train, "ENCODER_SHA", digest(encoder)))
        self.stack.enter_context(
            patch.object(prepare, "pack", return_value=(graphs, queue, summary))
        )
        self.stack.enter_context(
            patch("scibranch.provenance.original", return_value=root / "config.json")
        )
        self.fresh = self.stack.enter_context(
            patch.object(
                reader, "fresh", side_effect=lambda *_: reader.Tether(SciEncoder(self.config))
            )
        )

    def fit(self):
        monitor = Mock()
        monitor.stats.return_value = {}
        with destination(self.args.out) as stage:
            result = train.fit(self.args, stage, monitor)
        self.assertTrue(monitor.called)
        return result

    def test_fit_round_trip_and_identity(self):
        result = self.fit()
        self.assertEqual(result["steps"], 4)
        self.assertEqual(result["seed"], 5149)
        self.assertEqual(result["epochs"], list(prepare.EPOCHS))
        out = self.args.out
        self.assertEqual({f.name for f in out.iterdir()}, {"reader.safetensors", "frozen.json"})
        self.assertEqual(run.reader_identity(out, False)["reader"], result["weights"])
        with self.assertRaises(ValueError):
            run.reader_identity(out, True)
        with self.assertRaises(FileExistsError):
            self.fit()
        (out / "reader.safetensors").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            run.reader_identity(out, False)

    def test_schedule_or_source_change_rejected_before_training(self):
        self.args.manifest.write_text("{}", encoding="utf8")
        with self.assertRaises(ValueError):
            self.fit()
        self.fresh.assert_not_called()
        self.assertFalse(self.args.out.exists())

    def test_export_disagreement_leaves_no_model(self):
        with (
            patch.object(reader, "restore", side_effect=ValueError("corrupt")),
            self.assertRaisesRegex(ValueError, "corrupt"),
        ):
            self.fit()
        self.assertFalse(self.args.out.exists())

    def test_stated_learning_rates(self):
        self.assertAlmostEqual(train.rate(1, 1612), 1 / 129)
        self.assertEqual(train.rate(129, 1612), 1)
        self.assertLess(train.rate(130, 1612), 1)
        self.assertEqual(train.rate(1612, 1612), 0)
        with self.assertRaises(ValueError):
            train.rate(0, 1612)
        net = reader.Tether(SciEncoder(self.config))
        optimizer = reader.optimizer(net, torch.device("cpu"))
        self.assertEqual({g["lr"] for g in optimizer.param_groups}, {3e-5, 6e-4})
        self.assertEqual({g["weight_decay"] for g in optimizer.param_groups}, {0, 0.01})
