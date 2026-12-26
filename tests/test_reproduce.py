"""The command plan and ZIP path are testable without downloading any assets."""

import hashlib
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from paperweft.corpus import NER
from paperweft.mentions import NER_LIMITS
from paperweft.submit import read_input, validate_zip
from paperweft.tag import TARGETS
from study.predict_pairnet import infer_documents, run
from study.replay_validation import run as replay
from study.reproduce import command, prediction, steps


class Pipeline(unittest.TestCase):
    def test_validation_replay_separates_targets_from_inference(self):
        gold = {
            "doc_id": "x",
            "sentences": [["x"]],
            "ner": [[[0, 0, "Task"]]],
            "relations": [[]],
        }
        bare = {"doc_id": "x", "sentences": [["x"]]}
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            args = Namespace(
                data=folder,
                recipe=folder / "spec.json",
                out=folder / "replay.json",
                device="cpu",
                batch=1,
                chunk=1,
                threads=1,
            )
            args.recipe.write_text("{}", encoding="utf8")
            pred = [{**bare, "predicted_ner": gold["ner"], "predicted_rel": [[]]}]
            with (
                patch("study.replay_validation.source_docs", return_value=[gold]),
                patch(
                    "study.replay_validation.prepare",
                    return_value=({"task": "NER"}, {}, {}, None),
                ),
                patch(
                    "study.replay_validation.infer_documents", return_value=pred
                ) as infer,
                patch("builtins.print"),
            ):
                replay(args)
            self.assertEqual(infer.call_args.args[1], [bare])
            result = json.loads(args.out.read_bytes())
            self.assertEqual(set(result["metrics"]), {"ner", "ner_exact"})
            self.assertEqual(result["metrics"]["ner"]["f1"], 1)

    def test_train_and_submission_are_separate(self):
        root = Path("working directory")
        plan = list(steps(root, ["--device", "cpu"]))
        self.assertEqual([r[0] for r in plan].count("fit_reader"), 2)
        self.assertEqual([r[0] for r in plan].count("fit_pairnet"), 1)
        for row in plan:
            argv = command(row)
            self.assertNotIn("--fetch", argv)
            if "--phase" in argv:
                self.assertEqual(argv[argv.index("--phase") + 1], "validation")
            self.assertNotIn("study.predict_pairnet", argv)
            self.assertTrue(all("test.jsonl" not in x for x in argv))
        entity_plan = list(steps(root, [], variant="ner"))
        self.assertNotIn("links_probe", [r[0] for r in entity_plan])
        self.assertNotIn("fit_pairnet", [r[0] for r in entity_plan])
        self.assertEqual(entity_plan[-1][0], "predict_ner")
        with_gap = list(steps(root, [], variant="both", fetch=True))
        self.assertIn("--fetch", with_gap[0])
        self.assertEqual([r[0] for r in with_gap].count("fit_pairnet"), 2)
        self.assertIn("--gap", with_gap[-3])
        self.assertEqual(with_gap[-1][0], "replay_validation")
        paths = [command(r) for r in with_gap if r[0] == "fit_pairnet"]
        for row in paths:
            self.assertEqual(row[row.index("--seed") + 1], "1847")
        upload = prediction(
            root, "unlabelled.zip", "evaluation", "new", [], variant="both"
        )
        self.assertIn(root / "gap1847", upload)
        self.assertIn(root / "validation" / "recipe.json", upload)
        self.assertNotIn(root / "data", upload)

    def test_raw_annotations_never_reach_deployed_reader(self):
        for extra in ("ner", "predicted_rel", "relations", "clusters"):
            with self.assertRaises(ValueError):
                infer_documents(
                    None,
                    [{"doc_id": "x", "sentences": [["a"]], extra: []}],
                    None,
                    None,
                    None,
                )

    def test_ner_does_not_load_trees_or_create_edges(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            weights = root / "reader.safetensors"
            weights.write_bytes(b"reader")
            spec = {
                "task": "NER",
                "taggers": [hashlib.sha256(weights.read_bytes()).hexdigest()],
                "limits": NER_LIMITS,
                "mentions": {"peak": True, "consistency": 0.15},
            }
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps(spec), encoding="utf8")
            source = root / "input.jsonl"
            source.write_text(
                "".join(
                    json.dumps({"doc_id": str(i), "sentences": [["test", "case"]]})
                    + "\n"
                    for i in range(10)
                ),
                encoding="utf8",
            )
            args = Namespace(
                model=root,
                links=None,
                taggers=[root],
                encoders=[],
                source=source,
                phase="development",
                out=root / "result",
                recipe=recipe,
                device="cpu",
                temperature=None,
                batch=6,
                threads=1,
                chunk=10,
            )
            scores = np.zeros((20, TARGETS))
            scores[:, NER.index("Task")] = [0.25, 0.8] * 10
            with (
                patch("study.predict_pairnet.Links") as trees,
                patch("study.predict_pairnet.read_models", return_value=scores),
                patch("builtins.print"),
            ):
                run(args)
                trees.assert_not_called()
                receipt = json.loads((args.out / "receipt.json").read_bytes())
                self.assertEqual(receipt["task"], "NER")
                self.assertEqual(receipt["mentions"], 10)
                self.assertEqual(receipt["relations"], 0)
                self.assertEqual(receipt["encoder_revisions"], [])
                weights.write_bytes(b"unexpected")
                with self.assertRaisesRegex(ValueError, "Wrong NER model"):
                    run(args)

    def test_inference_preserves_article_order_across_chunks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("reader.safetensors", "pairnet.safetensors", "relations.json"):
                (root / name).write_bytes(b"mock")
            check = hashlib.sha256(b"mock").hexdigest()
            settings = {
                "taggers": [check],
                "encoders": [check],
                "relations": check,
                "limits": {
                    "tag_weight": 0.33,
                    "cut": 0.21,
                    "begin": 0.8,
                    "retain": 0.36,
                    "threshold": 0.2,
                    "alpha": 0.68,
                    "exponent": 1.1,
                },
                "mentions": {"peak": True, "consistency": 0.15},
            }
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps(settings), encoding="utf8")
            source = root / "input.jsonl"
            source.write_text(
                "".join(
                    json.dumps({"doc_id": str(i), "sentences": [["model", "X"]]}) + "\n"
                    for i in range(28)
                ),
                encoding="utf8",
            )
            args = Namespace(
                model=root,
                links=root,
                taggers=[root],
                encoders=[root],
                source=source,
                phase="evaluation",
                out=root / "first",
                recipe=recipe,
                device="cpu",
                temperature=None,
                batch=6,
                threads=1,
                chunk=10,
            )
            seen = []

            def infer(_args, docs, _model, _first, last, _monitor):
                self.assertTrue(last["peak"])
                seen.append(len(docs))
                return [
                    {
                        **doc,
                        "predicted_ner": [[[0, 1, "MLModel"]]],
                        "predicted_rel": [[]],
                    }
                    for doc in docs
                ]

            with (
                patch("study.predict_pairnet.Links"),
                patch("study.predict_pairnet.infer_chunk", side_effect=infer),
                patch("builtins.print"),
            ):
                run(args)
                self.assertEqual(seen, [10, 10, 8])
                original = args.out / "predictions.zip"
                documents = read_input(source, "evaluation")
                self.assertEqual(validate_zip(original, documents)["mentions"], 28)
                args.out = root / "second"
                args.chunk = 28
                run(args)
                self.assertEqual(
                    original.read_bytes(), (args.out / "predictions.zip").read_bytes()
                )
                args.temperature = 76
                with self.assertRaises(ValueError):
                    run(args)
