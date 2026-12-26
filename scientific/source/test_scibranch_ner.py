"""Numerical routing and integrity guards for NER, using synthetic articles."""
from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scibranch import ner
from scibranch.provenance import write


class TestDomainTransfer(unittest.TestCase):
    checks = {
        "minimum_gain": True,
        "minimum_vs_history": True,
        "paper_majority": True,
        "all_omissions_positive": True,
        "exact_change_limit": True,
    }

    def test_validation_gate(self):
        with tempfile.TemporaryDirectory() as stage:
            dest=Path(stage)/"decision.json"
            record={"lock":"first","weights":"fixed",
                    "replay":{"ner":{"can_advance":True,"gates":self.checks.copy()}}}
            write(dest,record)
            ner.eligible(dest,{"lock":"first","weights":"fixed"})
            for identity in ({"lock":"other","weights":"fixed"},{"lock":"first","weights":"other"}):
                with self.assertRaises(ValueError):
                    ner.eligible(dest,identity)

    def reject(self, decision):
        identity = {"lock": "first", "weights": "fixed"}
        payload = {**identity, "replay": {"ner": decision}}
        with tempfile.TemporaryDirectory() as stage:
            path = Path(stage) / "invalid.json"
            write(path, payload)
            with self.assertRaises(ValueError):
                ner.eligible(path, identity)

    def test_exact_gate_keys(self):
        for gates in ({}, {"a": True}, {**self.checks, "unknown": True}, None, [], True):
            with self.subTest(gates=gates):
                self.reject({"can_advance": True, "gates": gates})
        for key in self.checks:
            remaining = {k: v for k, v in self.checks.items() if k != key}
            with self.subTest(missing=key):
                self.reject({"can_advance": True, "gates": remaining})
                self.reject({"can_advance": True, "gates": {**remaining, "a": True}})

    def test_each_gate_requires_boolean_true(self):
        for key in self.checks:
            for value in (False, 0, 1, 1.0, "true", "false", None, [True], {"yes": True}):
                with self.subTest(key=key, value=value):
                    self.reject({"can_advance": True, "gates": {**self.checks, key: value}})

    def test_review_requires_affirmative_decision(self):
        for value in (False, 1, "true", None):
            with self.subTest(value=value):
                self.reject({"can_advance": value, "gates": self.checks})
        for malformed in ({}, {"can_advance": True}, {"gates": self.checks}, None, []):
            with self.subTest(malformed=malformed):
                self.reject(malformed)

    def test_refuses_side_channels(self):
        for docs in ([],[{"doc_id":"A","sentences":[["x"]],"ner":[[]]}]):
            with self.assertRaises(ValueError):
                list(ner.infer(None,docs,None))

    def test_votes_and_blocks(self):
        args=argparse.Namespace(modern=None,base=None,taggers=None,trained=None,device="cpu")
        docs=[{"doc_id":str(i),"sentences":[["Thing"]]} for i in range(12)]
        def words(model, readers, chunk, device, size, monitor):
            self.assertEqual(size,6)
            return np.zeros((len(chunk),20),dtype=np.float32)
        def sci(model,trained,chunk,device,monitor):
            return np.ones((len(chunk),20),dtype=np.float32)
        def predictions(rows,values,thresholds):
            np.testing.assert_allclose(values,1/3)
            self.assertIs(thresholds,ner.NER_LIMITS)
            return [row["doc_id"] for row in rows]
        with (patch.object(ner,"read_models",side_effect=words) as a,
              patch.object(ner,"predict",side_effect=sci) as b,
              patch.object(ner,"entities",side_effect=predictions)):
            self.assertEqual(list(ner.infer(args,docs,lambda:None)),list(map(str,range(12))))
            self.assertEqual([len(v.args[2]) for v in a.call_args_list],[10,2])
            self.assertEqual([len(v.args[2]) for v in b.call_args_list],[10,2])


if __name__=="__main__":
    unittest.main()
