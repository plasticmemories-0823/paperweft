"""Offline tests of graph fusion, independent counts, safety and local packaging."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from paperweft.corpus import NER
from paperweft.links import key_for
from paperweft.pairnet import SIZE
from paperweft.spans import CODES, COLUMN, describe
from paperweft.stack import Context
from paperweft.submit import validate_zip
from residual import audit, run
from residual.count import tally
from residual.inference import dual_decode
from residual.identity import PLAN_HASHES, check_sources, sha
from residual.pairs import histogram
from residual.policy import add_residual, build, fuse_sentence, ranked

HERE = Path(__file__).resolve().parents[1] / "evidence"
LIMITS = dict(alpha=.68, exponent=1.1, threshold=.265, cut=.15, begin=.8,
              retain=.36, tag_weight=.33)
RECIPE = dict(limits=LIMITS, mentions={"peak":True, "consistency":.15})
TRAINED = key_for((0, 0), (2, 3), "trainedOn")


def example(i=0):
    row = {"doc_id": "example-" + str(i),
           "sentences": [["Atlas", "learned", "Data", "X"]]}
    labels = [[[0, 0, "MLModel"], [2, 3, "Dataset"]]]
    edges = [[[0, 0, 2, 3, "trainedOn"]]]
    gold = {**row, "ner": labels, "relations": edges}
    guess = {**row, "predicted_ner": labels, "predicted_rel": edges}
    score = np.zeros((4, 2*len(NER)), dtype=np.float32)
    score[0,NER.index("MLModel")] = .95
    score[2:,NER.index("Dataset")] = .95
    return row, gold, guess, score


class Trees:
    heads = [(TRAINED, None, None)]

    def score_matrix(self, _, spans):
        pairs, _, _ = describe(spans)
        return pairs, np.full((len(pairs), 1), .8, dtype=np.float32)


def votes(_, latent, features):
    assert latent.shape == (4, SIZE)
    matrix = np.zeros((len(features), len(CODES)), dtype=np.float32)
    matrix[:,COLUMN[TRAINED]] = .8
    return matrix


class TestGraph(unittest.TestCase):
    def test_self_edge_keeps_two_roles_at_its_supported_position(self):
        original = [[0,1,"MLModel"],[4,4,"Dataset"]]
        links = [[0,1,4,4,"trainedOn"]]
        anchors = [[0,0,"MLModel"],[0,0,"ModelArchitecture"]]
        options = [((0,0),(0,0),"architecture",2)]
        names,edges = fuse_sentence(original,links,anchors,options)
        self.assertEqual(edges, links+[[0,0,0,0,"architecture"]])
        self.assertCountEqual(names, original+anchors)
        self.assertNotIn([0,1,"ModelArchitecture"],names)
        doc = {"doc_id":"self","sentences":[["a","b","c","d","e"]]}
        before = {**doc,"predicted_ner":[original],"predicted_rel":[links]}
        after = {**doc,"predicted_ner":[names],"predicted_rel":[edges]}
        run.verify_result(doc,before,after)
        broken = {**before,"predicted_rel":[links+[[0,1,0,1,"architecture"]]]}
        with self.assertRaises(ValueError):
            run.verify_result(doc,before,broken)
        with self.assertRaises(ValueError):
            run.verify_result(doc,broken,after)

    def test_self_edge_reuses_only_fully_supported_aliases(self):
        base = [[0,1,"MLModel"], [4,4,"Dataset"]]
        original = base + [[0,1,"ModelArchitecture"]]
        links = [[0,1,4,4,"trainedOn"]]
        anchors = [[0,0,"MLModel"],[0,0,"ModelArchitecture"]]
        options = [((0,0),(0,0),"architecture",3)]
        names,edges=fuse_sentence(original,links,anchors,options)
        self.assertCountEqual(names,original)
        self.assertEqual(edges,links+[[0,1,0,1,"architecture"]])
        names,edges=fuse_sentence(base+[[0,1,"Method"]],links,anchors,options)
        self.assertEqual(edges[-1],[0,0,0,0,"architecture"])
        self.assertNotIn([0,1,"ModelArchitecture"],names)
        exact = [[0,1,"MLModel"], [0,1,"ModelArchitecture"]]
        names,edges=fuse_sentence(base,links,exact,[((0,1),(0,1),"architecture",2)])
        self.assertCountEqual(names,original)
        self.assertEqual(edges[-1],[0,1,0,1,"architecture"])

    def test_an_entity_repeated_twice_cannot_support_a_self_edge(self):
        duplicate = [[0,0,"MLModel"],[0,0,"MLModel"]]
        suggestion = [((0,0),(0,0),"architecture",3)]
        self.assertEqual(fuse_sentence([],[],duplicate,suggestion)[1],[])
        with self.assertRaises(ValueError):
            fuse_sentence(duplicate,[[0,0,0,0,"architecture"]],[],[])

    def test_training_count_deduplicates_only_symmetric_direction(self):
        docs = [{"relations": [[
            [0,0,2,3,"coreference"], [2,3,0,0,"coreference"],
            [0,0,1,1,"trainedOn"], [1,1,0,0,"trainedOn"],
        ]]}]
        self.assertEqual(histogram(docs), {1:1, 2:1})

    def test_signed_winner_needs_two_votes_and_old_cutoff(self):
        doc, _, _, score = example()
        graph = build(doc, score, score, Trees()).chart
        values = graph.trees.copy()
        self.assertEqual(ranked(graph, [values,values], LIMITS),
                         [(0, (0,0), (2,3), "trainedOn", 3)])
        reverse = np.zeros_like(values)
        reverse[:,COLUMN[-TRAINED]] = .94
        self.assertEqual(ranked(graph, [reverse,reverse], LIMITS),
                         [(0, (2,3), (0,0), "trainedOn", 2)])
        graph.weights[:] = .1
        self.assertEqual(ranked(graph, [reverse,reverse], LIMITS), [])
        with self.assertRaises(ValueError):
            ranked(graph, [values], LIMITS)

    def test_conflict_and_alias_reuse(self):
        previous = [[0,0,"MLModel"], [3,4,"Dataset"]]
        edges = [[0,0,3,4,"trainedOn"]]
        anchors = [[0,1,"MLModel"], [2,3,"Dataset"], [6,6,"Task"]]
        proposals = [((2,3),(0,1),"evaluatedOn",3), ((0,1),(6,6),"usedFor",2)]
        mentions, added = fuse_sentence(previous, edges, anchors, proposals)
        self.assertEqual(added, edges + [[0,0,6,6,"usedFor"]])
        self.assertEqual(mentions, previous + [[6,6,"Task"]])
        self.assertEqual(edges, [[0,0,3,4,"trainedOn"]])

    def test_reject_low_consensus_or_collapsed_spans(self):
        single = [[0,0,"MLModel"], [0,0,"ModelArchitecture"]]
        one = [((0,0),(0,0),"architecture",1)]
        self.assertEqual(fuse_sentence([], [], single, one), (single, []))
        old = [[0,2,"MLModel"], [3,3,"Dataset"]]
        edges = [[0,2,3,3,"trainedOn"]]
        distinct = [[0,0,"MLModel"], [2,2,"MLModel"]]
        guess = [((0,0),(2,2),"coreference",3)]
        self.assertEqual(fuse_sentence(old, edges, distinct, guess)[1], edges)

    def test_multiple_signed_guesses_same_pair_and_missing_endpoint(self):
        _, gold, guess, _ = example()
        empty = {**guess,"predicted_rel":[[]]}
        options = [(0,(0,0),(2,3),"trainedOn",2), (0,(2,3),(0,0),"usedFor",3)]
        self.assertEqual(add_residual(empty, gold["ner"], options), guess)
        with self.assertRaises(ValueError):
            add_residual(empty, [[]], options)
        with self.assertRaises(ValueError):
            add_residual(empty, gold["ner"], [(1,*options[0][1:])])
        self.assertEqual(add_residual(guess, [[]], []), guess)

    def test_decoder_never_receives_annotation_or_invalid_score(self):
        doc, gold, _, score = example()
        with self.assertRaises(ValueError):
            list(dual_decode([gold], score, score, Trees(), [None,None], RECIPE))
        for invalid in (np.zeros((3,20)), np.full_like(score, np.nan), score+1):
            with self.assertRaises(ValueError):
                build(doc, score, invalid, Trees())

    def test_full_dual_graph_with_synthetic_emissions(self):
        doc, gold, expected, score = example()
        weak = score.copy()
        weak[2:,NER.index("Dataset")] = .14
        latent = np.zeros((4,SIZE), dtype=np.float32)
        context = Context(None, weak, (latent,latent))
        options = SimpleNamespace(links=None, taggers=[None,None], contexts=[None,None],
                                  modern=None, base=None, trained=None, device="cpu")
        observed = []
        with (patch.object(run, "Links", return_value=Trees()),
              patch.object(run, "read_models", return_value=weak),
              patch.object(run, "predict", return_value=score),
              patch.object(run, "infer_views", return_value=context),
              patch("paperweft.stack.estimate", side_effect=votes),
              patch("residual.inference.estimate", side_effect=votes)):
            [(control, primary)] = list(run.infer(
                options,[doc],RECIPE,lambda: observed.append(True)
            ))
        self.assertGreater(len(observed), 0)
        self.assertEqual(control["predicted_rel"], [[]])
        self.assertEqual(primary, expected)
        self.assertEqual(tally(gold, primary)[2].tolist(), [1,1,1])

    def test_independent_assignment_is_one_to_one_and_typed(self):
        doc, gold, guess, _ = example()
        many = deepcopy(guess)
        many["predicted_ner"][0].append([2,2,"Dataset"])
        many["predicted_rel"][0].append([0,0,2,2,"trainedOn"])
        self.assertEqual(tally(gold, many)[2].tolist(), [1,2,1])
        wrong = deepcopy(guess)
        wrong["predicted_ner"][0][1][-1] = "Task"
        self.assertEqual(tally(gold, wrong)[2].tolist(), [0,1,1])
        with self.assertRaises(ValueError):
            run.verify_result(doc, guess, wrong)
        duplicate = deepcopy(guess)
        duplicate["predicted_rel"][0].append([2,3,0,0,"usedFor"])
        with self.assertRaises(ValueError):
            run.verify_result(doc, guess, duplicate)


class TestReview(unittest.TestCase):
    def test_gate_keys_and_values_are_exact(self):
        complete = dict.fromkeys(audit.GATES,True)
        audit.require_gates({"eligible":True,"checks":complete})
        samples = [{}, None, {"arbitrary":True}, {**complete,"extra":True}]
        for k in audit.GATES:
            samples.append({a:v for a,v in complete.items() if a!=k})
            samples.extend({**complete,k:value} for value in (False,1,"true",None))
        for invalid in samples:
            with self.assertRaises(ValueError):
                audit.require_gates({"eligible":True,"checks":invalid})
        with self.assertRaises(ValueError):
            audit.require_gates({"eligible":1,"checks":complete})

    def test_both_frozen_controls_and_identity(self):
        recorded = json.loads((HERE/"residual"/"encoding.json").read_bytes())
        identity = dict(lock=recorded["lock"], weights=recorded["third_reader"],
                        taggers=recorded["previous_taggers"], contexts=recorded["context_readers"],
                        ere_recipe=recorded["recipe"])
        self.assertEqual(run.check_release(HERE, identity), audit.FINGERPRINTS["fresh.json"])
        with self.assertRaises(ValueError):
            run.check_release(HERE, {**identity,"contexts":identity["contexts"][::-1]})
        with self.assertRaises(ValueError):
            run.check_release(None, identity)

    def test_drift_rejected_before_use(self):
        report = json.loads((HERE/"residual"/"fresh.json").read_bytes())
        report["records"]["residual"]["by_paper"][0][2][0] += 1
        with self.assertRaises(ValueError):
            audit.check_scores(report, "fresh")
        with self.assertRaises(ValueError):
            audit.fraction([True, 2, 1])
        with self.assertRaises(ValueError):
            audit.fraction([4, 1, 3])

    def test_protocol_or_driver_drift_blocks_approval(self):
        source = HERE/"residual"
        drivers = json.loads((source/"drivers.json").read_bytes())
        check_sources(source,drivers)
        for name in ("residual/run.py","residual/policy.py","paperweft/links.py",
                     "scibranch/reader.py"):
            changed = deepcopy(drivers)
            changed["sources"][name] = "0"*64
            with self.assertRaises(ValueError):
                check_sources(source,changed)
        with TemporaryDirectory() as scratch:
            here = Path(scratch)/"proof"
            shutil.copytree(source,here)
            for name in PLAN_HASHES:
                (here/name).write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    audit.approved(here)
                shutil.copyfile(source/name,here/name)

    def test_diagnostics_need_integer_evidence(self):
        source = HERE/"residual"
        for mode in ("cached","fresh"):
            report = json.loads((source/(mode+".json")).read_bytes())
            for name in ("standalone_only","ungated"):
                drift = deepcopy(report)
                drift["records"][name]["by_paper"][0][3][1] += 1
                with self.assertRaises(ValueError):
                    audit.check_scores(drift,mode)
        prior = json.loads((source/"history.json").read_bytes())
        prior["folds"][0]["fitted"][0] = 0
        with self.assertRaises(ValueError):
            audit.check_history(prior)

    def test_launch_thresholds_without_a_device(self):
        with (patch.object(run, "room") as room,
              patch.dict(run.os.environ, {"CUDA_VISIBLE_DEVICES":"0"}),
              patch.object(run.torch.cuda, "is_available", return_value=True),
              patch.object(run.torch.cuda, "is_bf16_supported", return_value=True),
              patch.object(run.subprocess, "check_output") as sample):
            run.preflight("cpu")
            sample.assert_not_called()
            room.assert_called_once_with(3900)
            sample.return_value="62,5600,15"
            self.assertEqual(run.preflight("cuda")["free_mib"], 5600)
            for state in ("62.1,5600,15", "62,5599,15", "62,5600,16", "60,nan,0"):
                sample.return_value=state
                with self.assertRaises(RuntimeError):
                    run.preflight("cuda")


class TestLocalFiles(unittest.TestCase):
    def test_validation_and_tokens_never_write_an_archive(self):
        doc, labelled, guess, _ = example()
        output = [(guess, guess)]
        with TemporaryDirectory() as scratch:
            base = Path(scratch)
            run.finalize(base/"dev","validation",{},[doc],output,labels=[labelled])
            report=json.loads((base/"dev/metrics.json").read_bytes())
            self.assertEqual(report["primary"]["by_paper"][0][2],[1,1,1])
            self.assertIs(report["eligible_for_submission"],False)
            run.finalize(base/"text","tokens",{},[doc],output)
            mark=json.loads((base/"text/independent-run.json").read_bytes())
            self.assertIs(mark["research_only"],True)
            self.assertIs(mark["original_submission"],False)
            self.assertFalse(list(base.rglob("*.zip")))
            with self.assertRaises(FileExistsError):
                run.finalize(base/"text","tokens",{},[doc],output)
            with self.assertRaises(ValueError):
                run.finalize(base/"bad","tokens",{},[labelled],output)

    def test_synthetic_archive_has_phase_and_replay_guards(self):
        rows = [example(i) for i in range(10)]
        docs = [r[0] for r in rows]
        output = [(r[2],r[2]) for r in rows]
        with TemporaryDirectory() as scratch:
            path = Path(scratch)/"archive"
            approval = {"approved_replay":audit.FINGERPRINTS["fresh.json"],
                        "approved_sources":audit.FINGERPRINTS["drivers.json"],
                        "driver_sha256":sha(Path(run.__file__)), "plans":dict(PLAN_HASHES),
                        "phase":"development", "device":"cuda"}
            for phase, meta in (("development",{}), ("evaluation",approval)):
                with self.assertRaises(ValueError):
                    run.finalize(path, phase, meta, docs, output)
            for bad in ({"device":"cpu"},{"plans":{}},{"driver_sha256":"x"},
                        {"approved_sources":""},{"phase":"evaluation"}):
                with self.assertRaises(ValueError):
                    run.finalize(path, "development", {**approval,**bad}, docs, output)
            run.finalize(path, "development", approval, docs, output)
            counts = validate_zip(path/"predictions.zip", docs)
            self.assertEqual(counts, {"documents":10,"mentions":20,"relations":10})
            self.assertIs(json.loads((path/"receipt.json").read_bytes())["uploaded"], False)


class TestEvaluationLaunch(unittest.TestCase):
    """Use real launch flow, parsers, graph decisions and ZIP on invented papers."""

    @staticmethod
    def document(index):
        slot = (11 * index + 5) % 29
        prefix = ["intro"]*(slot%3)
        words = ["M", "met", "D", str(slot)]
        if slot%4 == 3:
            words[0],words[2] = words[2],words[0]
        sentences = ([prefix] if prefix else []) + [words]
        row = {"doc_id":f"mixed-{slot}", "sentences":sentences}
        if index%2:
            row.update(ner=[[] for _ in sentences],relations=[],clusters=[])
        if index%4==1:
            row["doc_token_spans"]=[]
        return row

    def simulate(self, size, device="cuda"):
        documents = [self.document(i) for i in range(size)]
        source = json.loads((HERE/"residual/encoding.json").read_bytes())
        identity = dict(lock=source["lock"], weights=source["third_reader"],
                        taggers=source["previous_taggers"], contexts=source["context_readers"],
                        ere_recipe=source["recipe"])
        calls = []
        def scores(block, stage):
            calls.append((stage,[d["doc_id"] for d in block]))
            parts = []
            for doc in block:
                self.assertEqual(set(doc), {"doc_id","sentences"})
                ordinal = int(doc["doc_id"].split("-")[1])
                tokens = sum(doc["sentences"],[])
                self.assertEqual(tokens[-1],str(ordinal))
                table = np.zeros((len(tokens),2*len(NER)),dtype=np.float32)
                table[tokens.index("M"),NER.index("MLModel")] = .95
                if ordinal%4!=2:
                    confidence = .14 if ordinal%4==1 and stage!="science" else .95
                    table[tokens.index("D"),NER.index("Dataset")] = confidence
                parts.append(table)
            return np.concatenate(parts)

        def contexts(_, folder, block, location, batch, monitor):
            self.assertEqual((location,batch),("cuda",6))
            ids = []
            for doc in block:
                slot = int(doc["doc_id"].split("-")[1])
                ids += [slot] * sum(map(len,doc["sentences"]))
            latent = np.zeros((len(ids),SIZE),dtype=np.float32)
            latent[:,0] = ids
            return Context(None,scores(block,folder),(latent,latent))

        def classify(_,latent,features):
            slot = int(latent[0,0])
            self.assertTrue((latent[:,0] == slot).all())
            self.assertEqual(len(latent),4+slot%3)
            probs = np.zeros((len(features),len(CODES)),dtype=np.float32)
            code = -TRAINED if slot%4==3 else TRAINED
            probs[:,COLUMN[code]] = .95
            return probs

        with TemporaryDirectory() as scratch:
            folder = Path(scratch)
            src = folder/"invented.zip"
            dest = folder/"result"
            with ZipFile(src,"x") as archive:
                archive.writestr("test/example-input.jsonl",
                                 "\n".join(json.dumps(row)for row in documents)+"\n")
            args = SimpleNamespace(links=None,taggers=[None,None],contexts=["pair","gap"],
                                   modern=None,base=None,trained=None,source=src,out=dest,
                                   device=device,phase="evaluation",evidence=HERE)
            sensor = SimpleNamespace(stats=lambda:{"simulated":True})
            class NoDevice:
                def __init__(self,kind):
                    self.stats = sensor.stats
                def __call__(self,**kw):
                    return None
            with (patch.object(run,"check_assets",return_value=(identity,RECIPE)),
                  patch.object(run,"Watch",NoDevice),
                  patch.object(run,"preflight",return_value={"simulated":True}) as startup,
                  patch.object(run,"room"),
                  patch.object(run.torch,"set_num_threads"),
                  patch.object(run.torch,"set_num_interop_threads"),
                  patch.object(run,"Links",return_value=Trees()),
                  patch.object(run,"read_models",side_effect=lambda a,b,d,*z,**kw:scores(d,"old")),
                  patch.object(run,"predict",side_effect=lambda a,b,d,*z,**kw:scores(d,"science")),
                  patch.object(run,"infer_views",side_effect=contexts),
                  patch("paperweft.stack.estimate",side_effect=classify),
                  patch("residual.inference.estimate",side_effect=classify)):
                if size!=28 or device!="cuda":
                    message = "Missing or extra documents" if size!=28 else "requires CUDA"
                    with self.assertRaisesRegex(ValueError,message):
                        run.run(args)
                    self.assertFalse(dest.exists())
                    self.assertEqual(calls,[])
                    startup.assert_not_called()
                    return
                run.run(args)
                startup.assert_called_once_with("cuda")
            expected = [
                (stage,[row["doc_id"] for row in documents[i:i+10]])
                for i in range(0,28,10) for stage in ("old","science","pair","gap")
            ]
            self.assertEqual(calls,expected)
            self.assertEqual([len(keys) for stage,keys in calls if stage=="old"],[10,10,8])
            receipt = json.loads((dest/"receipt.json").read_bytes())
            self.assertEqual(receipt["documents"],28)
            self.assertIs(receipt["uploaded"],False)
            self.assertEqual(receipt["driver_sha256"],sha(Path(run.__file__)))
            self.assertEqual(receipt["plans"],PLAN_HASHES)
            self.assertEqual(receipt["archive_sha256"],sha(dest/"predictions.zip"))
            with ZipFile(dest/"predictions.zip") as archive:
                self.assertEqual(archive.namelist(),["predictions.jsonl"])
                outputs = archive.read("predictions.jsonl").splitlines()
            for raw,line in zip(documents,outputs,strict=True):
                output = json.loads(line)
                self.assertEqual(output["doc_id"],raw["doc_id"])
                self.assertEqual(output["sentences"],raw["sentences"])
                slot = int(raw["doc_id"].split("-")[1])
                words = sum(raw["sentences"],[])
                a,b = words.index("M"),words.index("D")
                expected = [] if slot%4==2 else [[a,a,b,b,"trainedOn"]]
                self.assertEqual(output["predicted_rel"][-1],expected)
                self.assertFalse(any(output["predicted_rel"][:-1]))

    def test_mixed_28_documents_in_three_chunks(self):
        self.simulate(28)

    def test_reject_wrong_sizes_before_inference(self):
        for n in (27,29):
            with self.subTest(count=n):
                self.simulate(n)

    def test_cpu_cannot_claim_reviewed_archive_identity(self):
        self.simulate(28,device="cpu")


if __name__ == "__main__":
    unittest.main()
