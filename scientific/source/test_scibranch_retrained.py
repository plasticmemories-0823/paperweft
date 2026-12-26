"""Synthetic reconstruction, identity, and output isolation checks."""
import json
import tempfile
import unittest
from pathlib import Path

from scibranch.assets import digest
from scibranch.provenance import read, write
from scibranch.retrained import collect, input_lines, record


class TestIndependentRun(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.docs=[{"doc_id":"one","sentences":[["Atlas","uses","Delta"]]}]
        self.out=[{**self.docs[0],"predicted_ner":[[[0,0,"MLModel"]]],"predicted_rel":[[]]}]

    def mock_reference(self):
        hashes=[]
        for label in ("reader291","reader1457"):
            model=self.root/label/"reader.safetensors"
            model.parent.mkdir()
            model.write_bytes(label.encode())
            hashes.append(digest(model))
        for folder,tag,k in (("entities","NER","ner"),("validation","ERE","re_plus")):
            pair=self.root/folder
            pair.mkdir()
            write(pair/"recipe.json",{"taggers":hashes})
            write(pair/"replay.json",{
                "task":tag,"recipe":digest(pair/"recipe.json"),
                "documents":10,"split":"GSAP-ERE labelled validation",
                "metrics":{k:{"tp":3,"gold":6,"proposed":4,"f1":0.6}},
            })

    def test_collect_binds_four_immutable_documents(self):
        self.mock_reference()
        out=self.root/"recipes"
        collect(self.root,out)
        self.assertEqual(len(list(out.iterdir())),4)
        for t,folder in (("ner","entities"),("ere","validation")):
            for f in ("recipe","replay"):
                self.assertEqual(digest(out/f"{t}-{f}.json"),digest(self.root/folder/(f+".json")))
        with self.assertRaises(FileExistsError):
            collect(self.root,out)

    def test_replaced_reader_rejected(self):
        self.mock_reference()
        (self.root/"reader291"/"reader.safetensors").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            collect(self.root,self.root/"invalid")

    def test_replaced_recipe_rejected(self):
        self.mock_reference()
        (self.root/"entities"/"recipe.json").write_text("{}")
        with self.assertRaises(ValueError):
            collect(self.root,self.root/"invalid")

    def test_validation_retains_no_documents(self):
        rows=[{**self.docs[0],"ner":[[[0,0,"MLModel"]]],"relations":[[]]}]
        folder=self.root/"validation"
        receipt=record(folder,{},"validation","cpu",self.docs,self.out,labelled=rows)
        self.assertEqual(receipt["metrics"]["ner"]["f1"],1)
        self.assertFalse(receipt["original_submission"])
        self.assertEqual([p.name for p in folder.iterdir()],["independent-run.json"])
        self.assertNotIn("Atlas",(folder/"independent-run.json").read_text())

    def test_only_local_entity_output(self):
        src=self.root/"input.jsonl"
        src.write_text(json.dumps(self.docs[0])+"\n",encoding="utf8")
        self.assertEqual(input_lines(src),self.docs)
        folder=self.root/"results"
        result=record(folder,{},"tokens","cpu",self.docs,self.out)
        self.assertEqual(set(p.name for p in folder.iterdir()),
                         {"local-entities.jsonl","independent-run.json"})
        self.assertEqual(read(folder/"independent-run.json"),result)
        self.assertTrue(result["research_only"])
        self.assertFalse(result["eligible_for_submission"])
        self.assertFalse(result["original_submission"])
        self.assertEqual(result["local_sha256"],digest(folder/"local-entities.jsonl"))
        self.assertEqual(json.loads((folder/"local-entities.jsonl").read_text()),self.out[0])
        with self.assertRaises(FileExistsError):
            record(folder,{},"tokens","cpu",self.docs,self.out)

    def test_rejects_labels_or_relations(self):
        src=self.root/"input.jsonl"
        src.write_text(json.dumps({**self.docs[0],"ner":[[[0,0,"Task"]]]}),encoding="utf8")
        with self.assertRaises(ValueError):
            input_lines(src)
        bad=[{**self.out[0],"predicted_rel":[[[0,0,0,0,"evaluatedOn"]]]}]
        with self.assertRaises(ValueError):
            record(self.root/"bad",{},"tokens","cpu",self.docs,bad)
        with self.assertRaises(ValueError):
            record(self.root/"bad",{},"development","cpu",self.docs,self.out)


if __name__=="__main__":
    unittest.main()
