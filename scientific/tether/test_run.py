"""Exercise the offline seal, evaluation and publication with synthetic articles."""

from __future__ import annotations

import hashlib
import json
import unittest
import zipfile
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from scientific import evaluate
from scientific.test_evaluate import article, proposal

from . import audit, run, runtime


class Deployment(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.text = self.root / "source.jsonl"
        self.docs = [article(i) for i in reversed(range(20))]
        raw = b"".join((json.dumps(doc) + "\n").encode() for doc in self.docs)
        self.text.write_bytes(raw)
        self.seal = self.root / "seal.json"
        self.out = self.root / "ERE"
        self.identity = {
            "control_replay": audit.FINGERPRINTS["fresh.json"],
            "tether_replay": audit.REFERENCE,
            "tether": {"reader": audit.READER},
            "sources": run.sources(),
        }
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(redirect_stdout(StringIO()))
        self.stack.enter_context(
            patch.object(evaluate, "INPUT_SHA", hashlib.sha256(raw).hexdigest())
        )
        self.models = self.stack.enter_context(
            patch.object(run, "models", side_effect=lambda *_: (deepcopy(self.identity), {}))
        )
        # No real CUDA or encoder calls in a packaging test.
        self.stack.enter_context(patch("torch.set_num_interop_threads"))
        self.stack.enter_context(patch("torch.set_num_threads"))
        self.monitor = self.stack.enter_context(patch.object(run, "Monitor"))
        self.monitor.return_value.stats.return_value = {}
        self.real_predict = run.predict
        self.infer = self.stack.enter_context(
            patch.object(run, "predict", side_effect=self.outputs)
        )

    def args(self, phase):
        tail = [
            "modern",
            "links",
            "base",
            "trained",
            "recipes",
            "lock",
            "reader",
            "--taggers",
            "a",
            "b",
            "--contexts",
            "c",
            "d",
        ]
        if phase in run.RELEASE:
            command = [
                phase,
                str(self.text),
                str(self.text),
                str(self.seal if phase == "seal" else self.out),
                *tail,
            ]
            if phase == "evaluation":
                command.extend(["--seal", str(self.seal)])
        else:
            command = [phase, str(self.text), str(self.out), *tail, "--device", "cpu"]
        return run.arguments(command)

    @staticmethod
    def outputs(args, docs, *unused):
        for doc in docs:
            yield (
                {key: proposal(doc, True) for key in audit.SYSTEMS},
                {"pairs": 1, "voted": 1, "excluded": []},
            )

    def test_sealed_run_preserves_other_track_and_order(self):
        ner = self.root / "NER"
        ner.mkdir()
        existing = ner / "predictions.zip"
        existing.write_bytes(b"existing NER")
        run.run(self.args("seal"))
        self.infer.assert_not_called()
        self.monitor.assert_not_called()
        run.run(self.args("evaluation"))
        self.assertEqual(self.infer.call_count, 1)
        self.assertEqual(existing.read_bytes(), b"existing NER")
        with zipfile.ZipFile(self.out / "predictions.zip") as z:
            self.assertEqual(z.namelist(), ["predictions.jsonl"])
            rows = [json.loads(line) for line in z.read("predictions.jsonl").splitlines()]
        self.assertEqual([r["doc_id"] for r in rows], [d["doc_id"] for d in self.docs])
        proof = json.loads((self.out / "receipt.json").read_bytes())
        self.assertEqual(proof["documents"], 20)
        self.assertEqual(proof["relations"], 20)
        self.assertEqual(proof["task"], "ERE")
        self.assertFalse(proof["uploaded"])
        self.assertEqual(proof["seal"], run.sha(self.seal))
        for phase in run.RELEASE:
            with self.assertRaises(FileExistsError):
                run.run(self.args(phase))

    def test_implementation_drift_is_rejected_before_inference(self):
        run.run(self.args("seal"))
        self.identity["sources"]["graph"] = "changed"
        with self.assertRaises(ValueError):
            run.run(self.args("evaluation"))
        self.infer.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_late_input_change_prevents_publication(self):
        run.run(self.args("seal"))

        def changed(*args):
            yield from self.outputs(*args)
            self.text.write_bytes(self.text.read_bytes() + b"\n")

        self.infer.side_effect = changed
        with self.assertRaises(ValueError):
            run.run(self.args("evaluation"))
        self.assertFalse(self.out.exists())

    def test_invalid_endpoint_no_archive(self):
        run.run(self.args("seal"))
        results = list(self.outputs(None, self.docs))
        results[-1][0]["tether"]["predicted_rel"][-1][0][0] = 99
        self.infer.side_effect = lambda *_: iter(results)
        with self.assertRaises(ValueError):
            run.run(self.args("evaluation"))
        self.assertFalse(self.out.exists())

    def test_missing_document_or_mask_rejected(self):
        rows = list(self.outputs(None, self.docs))
        for bad in (rows[:-1], rows[::-1]):
            with self.assertRaises(ValueError):
                run.collect(self.docs, bad, validation=False)
        rows[-1][1]["voted"] = 0
        with self.assertRaises(ValueError):
            run.collect(self.docs, rows, validation=False)
        rows[-1][1]["excluded"] = [{"sentence": 1, "first": 0, "pairs": 1}]
        _, info = run.collect(self.docs, rows, validation=True)
        self.assertEqual(info["overflow"][0]["index"], 19)

    def test_independent_tokens_have_no_archive(self):
        run.run(self.args("tokens"))
        self.assertEqual(
            {p.name for p in self.out.iterdir()}, {"local-ere.jsonl", "independent-run.json"}
        )
        meta = json.loads((self.out / "independent-run.json").read_bytes())
        self.assertTrue(meta["research_only"])

    def test_validation_separates_labels_and_declines_unmatched_control(self):
        docs = self.docs[:10]
        labels = [
            dict(
                d,
                ner=proposal(d, True)["predicted_ner"],
                relations=proposal(d, True)["predicted_rel"],
            )
            for d in docs
        ]
        with patch.object(run, "corpus", return_value=labels):
            (self.root / "dev.jsonl").write_bytes(b"synthetic")
            args = self.args("validation")
            args.source = self.root
            run.run(args)
        self.assertEqual(self.infer.call_args.args[1], docs)
        self.assertEqual([p.name for p in self.out.iterdir()], ["metrics.json"])
        metrics = json.loads((self.out / "metrics.json").read_bytes())
        self.assertTrue(metrics["research_only"])
        self.assertFalse(metrics["accepted"])
        self.assertFalse(metrics["historical_controls_match"])
        self.assertEqual(metrics["records"]["tether"]["counts"][2], [10, 10, 10])

    def test_model_calls_in_two_ten_article_blocks(self):
        # Exercise the real predict generator and resource separation on CPU.
        args = self.args("evaluation")
        args.device = "cpu"
        stub = Mock(return_value=np.zeros((1, 20), dtype=np.float32))

        def decode(docs, *_):
            yield from self.outputs(args, docs)

        with ExitStack() as stack:
            stack.enter_context(patch("paperweft.links.Links"))
            stack.enter_context(patch("paperweft.submit.read_models", stub))
            stack.enter_context(patch("scibranch.reader.predict", stub))
            context = stack.enter_context(patch("paperweft.stack.infer_views"))
            restored = stack.enter_context(patch("scientific.tether.reader.restore"))
            driver = stack.enter_context(
                patch("scientific.tether.inference.decode_block", side_effect=decode)
            )
            result = list(self.real_predict(args, self.docs, {}, Mock()))
        self.assertEqual(len(result), 20)
        self.assertEqual(restored.call_count, 2)
        self.assertEqual(context.call_count, 4)
        self.assertEqual(
            [entry.args[0] for entry in driver.call_args_list], [self.docs[:10], self.docs[10:]]
        )


class DesktopStartup(unittest.TestCase):
    def test_checks_power_clock_and_available_video_memory(self):
        values = ["51", "6500", "72", "14.5", "650", "P5"]
        with patch.object(runtime.subprocess, "check_output") as query:
            query.return_value = ", ".join(values) + "\n"
            self.assertEqual(runtime._desktop_sample()["graphics_mhz"], 650)
            for i, value in enumerate(["52", "6499", "73", "14.6", "651", "P0"]):
                bad = values.copy()
                bad[i] = value
                query.return_value = ",".join(bad)
                self.assertIsNone(runtime._desktop_sample(), i)
            for invalid in ("", "N/A", "-1", "nan", "inf", "0"):
                for i in (0, 1, 3, 4):
                    bad = values.copy()
                    bad[i] = invalid
                    query.return_value = ",".join(bad)
                    self.assertIsNone(runtime._desktop_sample(), (i, invalid))
            query.side_effect = OSError("meter missing")
            self.assertIsNone(runtime._desktop_sample())

    def test_four_consecutive_samples_required(self):
        with (
            TemporaryDirectory() as directory,
            patch("residual.run.preflight", side_effect=RuntimeError("Insufficient GPU headroom")),
            patch.object(runtime, "_desktop_sample") as light,
            patch.object(runtime, "Watch") as watch,
            patch.object(runtime.time, "sleep") as wait,
        ):
            light.side_effect = [{"id": 1}, {"id": 2}, None] + [{"id": i} for i in range(4)]
            gate = runtime.Monitor("cuda", Path(directory))
            self.assertEqual([v["id"] for v in gate.startup["desktop_samples"]], list(range(4)))
            self.assertEqual(wait.call_count, 6)
            watch.return_value.assert_called_once_with(starting=True)

    def test_never_substitutes_for_another_check(self):
        with (
            TemporaryDirectory() as directory,
            patch("residual.run.preflight") as normal,
            patch.object(runtime, "_desktop_sample") as light,
            patch.object(runtime, "Watch"),
        ):
            normal.return_value = {"utilization_percent": 3.0}
            self.assertEqual(runtime.Monitor("cuda", Path(directory)).startup, normal.return_value)
            normal.side_effect = RuntimeError("Select the monitored GPU or CPU")
            with self.assertRaisesRegex(RuntimeError, "Select the monitored"):
                runtime.Monitor("cuda", Path(directory))
            normal.side_effect = RuntimeError("Insufficient GPU headroom")
            with self.assertRaisesRegex(RuntimeError, "headroom"):
                runtime.Monitor("cpu", Path(directory))
            light.assert_not_called()

    def test_still_stops_if_no_reliable_sample(self):
        with (
            TemporaryDirectory() as directory,
            patch("residual.run.preflight", side_effect=RuntimeError("Insufficient GPU headroom")),
            patch.object(runtime, "_desktop_sample", return_value=None) as sample,
            patch.object(runtime, "Watch") as watch,
            patch.object(runtime.time, "sleep"),
        ):
            with self.assertRaisesRegex(RuntimeError, "headroom"):
                runtime.Monitor("cuda", Path(directory))
            self.assertEqual(sample.call_count, 31)
            watch.return_value.assert_not_called()
            (Path(directory) / "STOP").touch()
            with self.assertRaises(InterruptedError):
                runtime.Monitor("cuda", Path(directory))
            self.assertEqual(sample.call_count, 31)


class Cooling(unittest.TestCase):
    def test_graph_batches_wait_for_a_cool_sample(self):
        gate = run.Monitor.__new__(run.Monitor)
        gate.device = "cuda"
        gate.stop = Mock()
        gate.stop.exists.return_value = False
        gate.watch = Mock(side_effect=[67, 62, 61])
        with patch("scientific.tether.runtime.room"), patch("scientific.tether.runtime.time.sleep"):
            self.assertEqual(gate.before_reader(), 61)
            self.assertEqual(gate.watch.call_count, 3)
            gate.stop.exists.return_value = True
            with self.assertRaises(InterruptedError):
                gate.before_reader()

    def test_cpu_has_no_graph_batch_sleep(self):
        gate = run.Monitor.__new__(run.Monitor)
        gate.device = "cpu"
        gate.stop = Mock()
        gate.stop.exists.return_value = False
        gate.watch = Mock(return_value=None)
        with (
            patch("scientific.tether.runtime.room"),
            patch("scientific.tether.runtime.time.sleep") as sleep,
        ):
            self.assertIsNone(gate.before_reader())
            sleep.assert_not_called()
