"""Release-specific packaging tests using artificial, unlabelled articles only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from paperweft.submit import parse
from scientific import evaluate as e


def article(i):
    return {"doc_id": f"example-{i}", "sentences": [["α", ""], ["M", "D"]]}


def proposal(doc, with_edges):
    return {
        **doc,
        "predicted_ner": [[], [[2, 2, "MLModel"], [3, 3, "Dataset"]]],
        "predicted_rel": [[], [[2, 2, 3, 3, "trainedOn"]] if with_edges else []],
    }


class TestPairedEvaluation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.docs = [article(i) for i in reversed(range(20))]
        self.out = self.root / "new"
        self.receipts = {"NER": {"edits": {"final": 40}}, "ERE": {}}

    def predictions(self):
        return {task: [proposal(d, task == "ERE") for d in self.docs] for task in e.ARCHIVES}

    def test_order_and_validation(self):
        self.assertEqual(list(e.batches(self.docs)), [self.docs[:10], self.docs[10:]])
        for rows in (self.docs[:-1], self.docs + [article(21)],
                     [dict(self.docs[0], ner=[]), *self.docs[1:]]):
            with self.assertRaises(ValueError):
                list(e.batches(rows))

    def test_identical_text_different_archives(self):
        raw = b"".join((json.dumps(d) + "\n").encode() for d in self.docs)
        paths, digests = {}, {}
        for name in e.ARCHIVES:
            p = self.root / (name + ".zip")
            with zipfile.ZipFile(p, "w") as arc:
                arc.writestr(e.INPUT_NAME, raw)
                arc.writestr("README", name)
            paths[name] = p
            digests[name] = e.digest(p)
        plain = self.root / "input.jsonl"
        plain.write_bytes(raw)
        with patch.object(e, "ARCHIVES", digests), patch.object(
            e, "INPUT_SHA", hashlib.sha256(raw).hexdigest()
        ):
            text, ids = e.inputs(paths["NER"], paths["ERE"])
            self.assertEqual(ids, digests)
            self.assertEqual(parse(text, 20), self.docs)
            self.assertEqual(e.inputs(plain, paths["ERE"])[0], raw)
            with self.assertRaises(ValueError):
                e.inputs(paths["ERE"], paths["NER"])
            plain.write_bytes(raw + b"\n")
            with self.assertRaises(ValueError):
                e.inputs(plain, paths["ERE"])

    def test_publish_separate_verified_archives(self):
        e.export(self.out, self.docs, self.predictions(), self.receipts)
        for task, edges in (("NER", 0), ("ERE", 20)):
            folder = self.out / task
            receipt = json.loads((folder / "receipt.json").read_bytes())
            self.assertEqual(receipt["documents"], 20)
            self.assertEqual(receipt["relations"], edges)
            self.assertEqual(receipt["mentions"], 40)
            with zipfile.ZipFile(folder / "predictions.zip") as arc:
                self.assertEqual(arc.namelist(), ["predictions.jsonl"])
                self.assertEqual(arc.read("predictions.jsonl"),
                                 (folder / "predictions.jsonl").read_bytes())
        with self.assertRaises(FileExistsError):
            e.export(self.out, self.docs, self.predictions(), self.receipts)

    def test_bad_second_graph_leaves_no_first_archive(self):
        preds = self.predictions()
        preds["ERE"][-1]["predicted_rel"] = [[], [[2, 2, 1, 1, "trainedOn"]]]
        with self.assertRaises(ValueError):
            e.export(self.out, self.docs, preds, self.receipts)
        self.assertFalse(self.out.exists())

    def test_refuse_swapped_outputs_or_wrong_entity_count(self):
        preds = self.predictions()
        for bad in ({"NER": preds["ERE"], "ERE": preds["NER"]},
                    {"NER": preds["NER"], "ERE": preds["NER"]}):
            with self.assertRaises(ValueError):
                e.export(self.out, self.docs, bad, self.receipts)
            self.assertFalse(self.out.exists())
        self.receipts["NER"]["edits"]["final"] = 39
        with self.assertRaises(ValueError):
            e.export(self.out, self.docs, preds, self.receipts)
        self.assertFalse(self.out.exists())
