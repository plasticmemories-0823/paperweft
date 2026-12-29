# IE4ML evaluation on 20 papers

The [competition](https://www.codabench.org/competitions/18734/) released
two official evaluation inputs on December 28, 2026. The ZIP files differ
because the instructions are specific to each task. Their tokenized
articles are identical. The release contains **20 papers**, 3,966 sentences
and 107,309 tokens. We keep all 121 blank tokens because an offset refers
to the original token sequence.

The [evaluation driver](evaluate.py) processes the articles in their
original order, ten at a time. Within a block it encodes the words once
with each of the three entity readers. It uses those three separate
probability matrices in two ways.

* **NER** uses the [calibrated boundaries](anchor/README.md). It selected
  11,324 entities. The submission contains no relations.
* **ERE** uses the mean of the two ModernBERT readers for the main
  graph and adds edges using the [second graph](RESIDUAL.md). It selected
  12,211 entities and 5,822 directed relations. This graph keeps its own
  entity set so the endpoints of an accepted edge cannot disappear when
  the NER decoder changes a boundary.

Both decoders run automatically. The entry point rejects mismatched track
inputs, changed model files, labelled data, partial results and reused
output folders. It verifies each complete archive before making the pair
available together. It never contacts the competition platform.

## Results of the first evaluation run

| Task | CodaBench submission | Ranking measure | F1 |
| --- | ---: | --- | ---: |
| NER | 1199563 | Partial-match entity micro F1 | 0.7140 |
| ERE | 1199564 | Partial-match RE+ micro F1 | 0.4137 |

These scores come from the [evaluation leaderboard](https://www.codabench.org/competitions/18734/#/results-tab).
The board retains each participant's best result. The local
[validation comparison](README.md) uses ten other papers.

The later [Tether experiment](tether/README.md) adds a reader to the
wide ERE graph. It has its own paired validation and ERE-only packaging
command. The results above and the paired command below still describe
the first evaluation run.

## Check the format without competition data

Run these commands from the repository root with the
[project dependencies](../requirements.txt). The tests use synthetic
articles and temporary archives. They cover track swaps, tampered
inputs, invalid relations, document order and failure of the second
decoder's output checks.

~~~powershell
$env:PYTHONPATH = "$PWD;$PWD/scientific/source"
python -B -m unittest scientific.test_evaluate -v
python -B -m scientific.evaluate --help
~~~

## Reproduce the archived inference procedure

This entry point is specific to the original deployment. It requires
a CUDA device with BF16 support, the authorized input archives, the
original weights and the approved validation evidence. The repository
publishes the code, configuration and evidence. It excludes article text,
predictions and model weights. For independent training runs, follow
[reader retraining](RETRAINED.md), [the boundary model](anchor/README.md)
and [relation inference on tokens](RESIDUAL.md#reproduce-locally). Those
paths support new weight digests. They do not certify a new training run
as the archived model.

In the example, `runs/reference` contains the ModernBERT base files,
entity readers, relation encoders and LightGBM heads in the
[training layout](../README.md#reproduce-the-experiment).
`scientific/work` contains the converted SciBERT base, its trained
reader and the fitted anchor calibrator. The two inputs can also be
copies of the original uncompressed JSONL file. Keep all data files local.
Use a fresh destination on every run.

~~~powershell
$env:PYTHONPATH = "$PWD;$PWD/scientific/source"
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = '0'
$ref = 'runs/reference'
$work = 'scientific/work'
$evidence = 'scientific/evidence'
$inputs = @('inputs/ie4ml-ner-evaluation-input.zip', 'inputs/ie4ml-ere-evaluation-input.zip')
$models = @("$ref/base", "$ref/links", "$work/base", "$work/sci", 'docs/results', "$evidence/frozen.json", $evidence, "$work/anchor-model")
$readers = @('--taggers', "$ref/reader291", "$ref/reader1457", '--contexts', "$ref/pair1847", "$ref/gap1847")
python -B -m scientific.evaluate @inputs runs/evaluation @models @readers
if ($LASTEXITCODE) { throw "Evaluation failed" }
~~~

Use `runs/evaluation/NER/predictions.zip` for NER and
`runs/evaluation/ERE/predictions.zip` for ERE. Each contains one
`predictions.jsonl` at its root. The individual receipt files stay
outside the ZIPs. The driver hash, input checksums and submission
checksums are in the [run record](evidence/evaluation.json).
