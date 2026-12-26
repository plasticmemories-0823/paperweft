import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from paperweft.submit import package, parse, read_input, validate_zip


def sample(i):
    return {
        "doc_id": str(i),
        "sentences": [["α", "を", "学習"], ["Use", "decoder", "B", "."]],
    }


def example(d):
    return {**d, "predicted_ner": [[], [[4, 5, "MLModel"]]], "predicted_rel": [[], []]}


class Submit(unittest.TestCase):
    def test_organizer_envelope_drops_extra_fields(self):
        for labels in ([], [[], []]):
            row = dict(
                sample(1),
                ner=labels,
                relations=labels,
                clusters=[],
                doc_token_spans=[[a, a + 1] for a in range(7)],
            )
            self.assertEqual(parse(json.dumps(row).encode(), 1), [sample(1)])
            row.pop("doc_token_spans")
            self.assertEqual(parse(json.dumps(row).encode(), 1), [sample(1)])

    def test_refuse_labelled_or_unrecognised_envelope(self):
        row = dict(sample(1), ner=[], relations=[], clusters=[], doc_token_spans=[])
        for field in ("ner", "relations", "clusters"):
            for value in ([[[0, 0, "Task"]], []], [False, []], None, [[], [], []]):
                with self.assertRaises(ValueError):
                    parse(json.dumps({**row, field: value}).encode(), 1)
        with self.assertRaises(ValueError):
            parse(json.dumps({**row, "annotator": 0}).encode(), 1)

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            docs = [sample(i) for i in range(10)]
            arc = d / "input.zip"
            data = "".join(
                json.dumps(x, ensure_ascii=False) + "\n" for x in docs
            ).encode("utf8")
            with zipfile.ZipFile(arc, "x") as f:
                f.writestr("ie4ml-development-input.jsonl", data)
            self.assertEqual(read_input(arc, "development"), docs)
            with self.assertRaises(ValueError):
                read_input(arc, "evaluation")
            result = package(d, docs, map(example, docs))
            self.assertEqual(
                (10, 10, 0),
                (result["documents"], result["mentions"], result["relations"]),
            )
            with self.assertRaises(ValueError):
                validate_zip(d / "predictions.zip", docs[::-1])

    def test_reject_labels_duplicates_and_wrong_tokens(self):
        for bad in [
            {**sample(1), "ner": []},
            {**sample(1), "sentences": [[5]]},
            {**sample(1), "doc_id": ""},
        ]:
            with self.assertRaises(ValueError):
                parse(json.dumps(bad).encode(), 1)
        with self.assertRaises(ValueError):
            parse(((json.dumps(sample(1)) + "\n") * 2).encode(), 2)

    def test_missing_endpoint(self):
        with tempfile.TemporaryDirectory() as d:
            x = sample(0)
            pred = example(x)
            pred["predicted_rel"][1].append([4, 5, 6, 6, "isComparedTo"])
            with self.assertRaises(ValueError):
                package(Path(d), [x], [pred])
