# Tether for IE4ML relation extraction

Tether reads all candidate relations in a sentence together. A relation
can use evidence from neighboring candidates, including pairs without a
training label. It changes one probability matrix in PaperWeft's
[wide graph](../RESIDUAL.md). The original two-graph decoder, the separate
NER system and the [paired evaluation command](../EVALUATION.md) are
unchanged. This directory contains source code, synthetic tests and
aggregate counts. Keep articles, emissions, weights and predictions local.

## Paired validation

On ten previously used **GSAP-ERE validation papers**, Tether increased
partial-match RE+ micro F1 from **0.484574 to 0.494308**. It recovered
58 more reference relations while proposing 100 more links. Scores here
describe a local experiment. The organizers evaluate 20 other articles.

| Decoder | Partial hits | Exact hits | Proposed | Gold | Partial F1 | Exact F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous two graphs | 1,657 | 1,431 | 3,028 | 3,811 | 0.484574 | 0.418482 |
| Two graphs with Tether | 1,715 | 1,476 | 3,128 | 3,811 | 0.494308 | 0.425422 |

Partial RE+ improved on 9 papers and exact RE+ on 7. Omitting one paper
at a time left a pooled partial F1 gain between 0.008290 and 0.011464.
The descriptive 95% paired bootstrap interval was [+0.005762, +0.015088]
for partial F1 and [+0.002344, +0.011424] for exact F1, resampling whole
papers 4,096 times with seed 7121. These estimates reuse earlier validation
papers and give no guarantee of a leaderboard improvement. The entity
overlap F1 inside ERE declined by 0.000364. Standalone NER uses its own
predictions.

We fixed one candidate before scoring. Both original systems had to
reproduce the [previous per-paper counts](../evidence/residual/fresh.json).
The decision compared the two complete graphs. The partial F1 gain had
to reach 0.004, improve at least six articles, and stay positive after
each single-article omission. An exact F1 drop greater than 0.002 would
also reject the candidate. All four checks passed. [The audit](audit.py)
recomputes these criteria with integer fractions from [anonymous count
triples](reference.json). The two wide-only graphs are diagnostics.

## What changes in the model

* [Graph packing](graph.py) preserves PaperWeft's candidate order. One
  pair of typed markers encloses each span. Spans with several roles
  keep their full type bit mask. Each batch keeps complete sentence
  graphs together. We add up to 16 WordPieces of context on either side.
  Long sentences retain markers and lexical endpoints first. If they
  cannot fit within 512 positions, or the sentence exceeds 7,000 pairs,
  every pair in it keeps the original vote. The receipt records these
  omissions. All 16,978 wide pairs received a vote in validation.
* [The reader](reader.py) starts from the converted SciBERT backbone.
  It combines four boundary states, type bits, pair geometry and
  interactions between the two endpoints. Each edge sends gated
  messages to both endpoints. Its update excludes its own messages,
  including both contributions at a self-edge. A second classifier
  supplies the auxiliary training loss. Both heads use the same 39
  signed classes as PaperWeft.
* [Target projection](alignment.py) first matches identical boundaries
  with at least one common type. Other overlaps qualify only if each
  endpoint has exactly one compatible partner in the remaining graph.
  Projected direction follows the proposed coordinates. Unmatched,
  conflicting and single-role self-relations receive the ignore label.
  They can exchange messages in a supervised graph. A matched pair with
  no relation is a supervised negative.
* [Inference](inference.py) replaces only the wide neural vote with
  `(2 × old_neural + tether) / 3` on covered pairs. The original fusion
  uses 68% of this vote and 32% of the tree predictions. The narrow
  graph still has only its two original neural readers and lexical trees.
  Both controls use the same narrow options as the candidate. The
  existing consensus check, thresholds and endpoint protection stay in
  effect.

## Local checks

Use the [project environment](../../requirements.txt). The following
PowerShell 7 examples run from the PaperWeft repository root. The tests
exercise small synthetic graphs, a miniature BERT training and reload,
integer admission boundaries, and a 20-article archive. The audit only
requires the committed evidence.

~~~powershell
$env:PYTHONPATH = "$PWD;$PWD/scientific/source"
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
python -B -m unittest discover -s scientific/tether -t . -v
python -B -m scientific.tether.audit
~~~

## Rebuild the reader from the public training split

Follow [Prepare a new control](../RETRAINED.md#prepare-a-new-control) and
[Train the additional reader](../RETRAINED.md#train-the-additional-reader)
from their specified working directory. Those instructions obtain the
[GSAP-ERE release](https://doi.org/10.60914/c4c1d-s0587), the pretrained
backbones, the five original readers and the tree model. Then return to
the repository root and set the environment above. Choose `cpu` for a
CPU build or `cuda` for a monitored BF16 device. Use the same device and
control files throughout a comparison.

The nine [held-out taggers](../anchor/folds.py) train on two article
folds and emit probabilities only for the third. Reuse those files if
you already completed [the anchor reader training](../anchor/README.md).
Otherwise run the loop once with a fresh cache.

~~~powershell
$work = 'scientific/work'
$ref = "$work/reference"
$cache = "$work/anchor-readers"
$device = 'cuda'
foreach ($fold in 0..2) {
    foreach ($reader in 'm1','m2','s') {
        python -B -m scientific.anchor.folds "$ref/data" "$ref/base" "$work/base" "$work/encoder" $cache --device $device --reader $reader --fold $fold
        if ($LASTEXITCODE) { throw "Reader failed on fold $fold for $reader" }
    }
}
~~~

The preparation command checks every fold receipt and omitted array.
It reconstructs both graph sets before writing a small manifest. Training
rebuilds them in memory and checks the tensors and batch order against
that manifest. A compatible older cache requires the exact original fold
trainer digest via `--reader-source-sha256` on **both** commands.

~~~powershell
$graphs = @("$ref/data", $cache, "$work/base")
$manifest = "$work/tether-graphs.json"
python -B -m scientific.tether.prepare @graphs $manifest
if ($LASTEXITCODE) { throw 'Graph preparation failed' }
python -B -m scientific.tether.train @graphs "$work/encoder" $manifest "$work/tether" --device $device
~~~

The archived run used 80 articles and 551,842 words. Gold graphs supplied
96,053 pairs. Of 161,922 held-out pairs, 72,842 carried a training label,
including 21,270 positives. We used seed 5149 and four epochs alternating
gold and held-out graphs, in that order. The archived schedule had 418,
388, 418 and 388 updates. AdamW uses peak rates of 3e−5 for the encoder
and 6e−4 elsewhere, 8% linear warm-up, cosine decay and gradient clipping
at norm 1. CUDA uses BF16 autocast with FP32 reductions. Only the final
model is exported, after a reload check. New reader probabilities may
change the graph sizes, update count and resulting weights.

## Validate or predict with a new training run

~~~powershell
$models = @("$ref/base", "$ref/links", "$work/base", "$work/sci", "$work/controls", "$work/new-lock.json", "$work/tether")
$readers = @('--taggers', "$ref/reader291", "$ref/reader1457", '--contexts', "$ref/pair1847", "$ref/gap1847")
python -B -m scientific.tether.run validation "$ref/data" "$work/tether-validation" @models @readers --device $device

$sample = '{"doc_id":"example","sentences":[["We","trained","Atlas","on","River","."]]}'
[IO.File]::WriteAllText("$PWD/$work/sample.jsonl",$sample+[char]10,[Text.UTF8Encoding]::new($false))
python -B -m scientific.tether.run tokens "$work/sample.jsonl" "$work/tether-example" @models @readers --device $device
~~~

Validation strips annotations before inference. It compares four systems
with both maximum matching and independent assignment, then saves
`metrics.json`. The `gates` field evaluates the relative improvement.
`historical_controls_match` records whether both previous systems also
reproduced the archived article counts. A fresh fit can differ from those
counts. The original study used saved CUDA emissions and fresh relation
head predictions. The command above re-encodes each paper from the supplied
checkpoints. The `tokens` command accepts a local unlabelled JSONL file
and writes `local-ere.jsonl` and a research receipt. Both commands work
with independently trained models. Neither creates a competition package.

## Reproduce the sealed ERE package

This path requires both original [evaluation inputs](../EVALUATION.md),
the archived model files and their receipts. It uses the original
20-article release in two ordered blocks of ten. The NER input is used
only to verify that the token sequences match. Choose a new destination
for each output file or directory.

~~~powershell
$ref = 'runs/reference'
$work = 'scientific/work'
$inputs = @('inputs/ie4ml-ner-evaluation-input.zip', 'inputs/ie4ml-ere-evaluation-input.zip')
$models = @("$ref/base", "$ref/links", "$work/base", "$work/sci", 'docs/results', 'scientific/evidence/frozen.json', "$work/tether")
$readers = @('--taggers', "$ref/reader291", "$ref/reader1457", '--contexts', "$ref/pair1847", "$ref/gap1847")
$seal = 'runs/ere-seal.json'
python -B -m scientific.tether.run seal @inputs $seal @models @readers
if ($LASTEXITCODE) { throw 'Release checks failed' }
$env:CUDA_VISIBLE_DEVICES = '0'
python -B -m scientific.tether.run evaluation @inputs runs/tether-ere @models @readers --seal $seal
~~~

The first command checks both input digests, the original deployment,
the additional reader and the paired validation record without running
inference. The second requires the same code and assets before and after
inference. CUDA startup checks for BF16, at least 5,600 MiB free video
memory, at most 62 °C and at most 15% GPU activity. Desktop compositing
at low clock speeds can exceed that activity threshold. In this case
the driver also accepts four consecutive samples two seconds apart in
P5 or P8 with at least 6,500 MiB free, at most 51 °C, at most 72% activity,
at most 14.5 W and a graphics clock of at most 650 MHz. The receipt records
all four samples. Unavailable power or clock data disables this option.
Later checks wait
for available host memory and cooling. The FP32 reader waits for a sample
below 62 °C before each batch. These checks sample resource usage and do
not bound instantaneous peaks. An empty `STOP` file in the output's parent
directory interrupts at a monitor check.

The [driver](run.py) verifies the ZIP before exposing the output directory.
The single member is `predictions.jsonl`. Only the ERE package is produced.
The separate receipt records graph coverage, model identities and archive
hashes. The code never uploads an archive.
