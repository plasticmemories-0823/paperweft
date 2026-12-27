# Reader agreement for entity boundaries

Two names can overlap in a sentence. Even readers that agree on the type
may disagree about the first word. This optional NER decoder retains a
representative word for each protected mention. A replacement must still
cover that word, improve both confidence and boundary support, and avoid
the other mentions of that type. Greater disagreement between readers
raises the evidence required to make an edit.

| Local comparison | Three-reader overlap F1 | Revised overlap F1 | Three-reader exact F1 | Revised exact F1 |
| --- | ---: | ---: | ---: | ---: |
| 80 training papers, held predictions | 0.783085 | 0.786492 | 0.698688 | 0.712958 |
| 10 validation papers, archived reader scores | 0.782959 | 0.787445 | 0.709342 | 0.719600 |
| 10 validation papers, fresh batch-six replay | 0.782762 | 0.787562 | 0.708736 | 0.719409 |

The training comparison helped select this rule. A first interval-only
decoder improved overall F1 but lost ground on one reader fold. We then
added protection and compared four suppression rules and three addition
thresholds. Among the passing points within 0.0002 of the highest overlap
F1 we preferred the strongest worst-fold gain. The selected thresholds
are 0.390 for suppression and 0.440 for adding a mention.

The archived comparison uses the [cached three-reader control](../evidence/cached.json).
It found 5,281 matches in 6,696 proposals, compared with 5,339 matches in
6,921. The revision removed 167 false positives at the cost of 58 matches.
Seven papers improved in overlap F1. The minimum gain after leaving out
one paper was 0.002400. A 4,096-draw paired bootstrap by article gave a
descriptive 95% interval of [+0.000369, +0.009860]. Earlier work also used
these papers. New checkpoints and batch sizes can change the numbers.
The competition uses separate inputs.

## How the decoder works

[Span construction](features.py) takes the union of four partitions of
the pooled token scores and one partition per reader. The two [training
targets](train.py) are anchor coverage and exact typed equality. During
training, the highest-scoring word of a reference span is its anchor.
Two disjoint fragments of a single mention cannot both cover its anchor.
At prediction time only the three readers' probabilities and the input
tokens are available. The [edit policy](policy.py) uses the strongest
word of each original proposal and resolves conflicts with weighted
interval scheduling separately for each sentence and type. This keeps
cross-type nesting possible. The final metric uses the original maximum
one-to-one overlap matcher.

## Rebuild from the public training split

Use the [project dependencies](../../requirements.txt) and follow
[the three-reader setup](../RETRAINED.md) through training the additional
reader. The examples below run in PowerShell from the **repository root**
after that setup. Keep its generated files in `scientific/work`. The
synthetic tests use only NumPy, LightGBM and the local project modules.

~~~powershell
$env:PYTHONPATH = "$PWD;$PWD/scientific/source"
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -B -m unittest scientific.anchor.test_anchor scientific.test_anchor_ner -v
~~~

The nine reader fits below are separate from the three readers that
supply final inference. Each fit excludes one third of the 80 training
papers. The public GSAP-ERE data and model sources are listed in the
[PaperWeft guide](../../README.md) and the [scientific reader guide](../EXPERIMENT.md).
Use `cpu` for a CPU build or `cuda` on a compatible BF16 device with
NVIDIA monitoring. Start each fit with an unused output subdirectory.

~~~powershell
$work = 'scientific/work'
$ref = "$work/reference"
$cache = "$work/anchor-readers"
$device = 'cuda'
foreach ($fold in 0..2) {
    foreach ($reader in 'm1','m2','s') {
        python -B -m scientific.anchor.folds "$ref/data" "$ref/base" "$work/base" "$work/encoder" $cache --device $device --reader $reader --fold $fold
        if ($LASTEXITCODE) { throw "Failed on $fold $reader" }
    }
}
python -B -m scientific.anchor.train "$ref/data" $cache "$work/anchor-model" --check-folds
~~~

The calibration step reads only the 80 training articles. It checks the
reader identities, article assignments, word counts, recipes and array
digests. For an older compatible cache the optional
`--reader-source-sha256` pins the exact reader training script that created
it. The default pins [folds.py](folds.py) in this checkout.

`--check-folds` produces an additional held-article report. Within each
reader holdout it divides the papers into three blocks. Both calibrators
are fitted on the other two blocks and scored on the remaining block.
The full fit then uses all the held predictions. In our run this gave
95,143 proposals with 146 features. Each of the two LightGBM heads has
116 trees. Keep the manifest SHA-256 printed by the training command.

## Use in the existing prediction path

`apply` accepts 1 to 10 **unlabelled** articles, each with exactly
`doc_id` and `sentences`. Supply separate float32 matrices in the order
ModernBERT seed 291, ModernBERT seed 1457 and SciBERT seed 3671. Each has
one row per original word in article order. The ten membership columns
follow [NER](../../paperweft/corpus.py) and the ten start columns follow
the same order. Keep the two ModernBERT emissions separate.

~~~python
from pathlib import Path

from paperweft.submit import read_models
from scibranch.reader import predict
from scientific.anchor import apply, load


def extract(docs, manifest_sha256, device="cpu"):
    work = Path("scientific/work")
    ref = work / "reference"
    model = load(work / "anchor-model", manifest_sha256)
    scores = [
        read_models(ref / "base", [ref / name], docs, device, 6)
        for name in ("reader291", "reader1457")
    ]
    scores.append(predict(work / "base", work / "sci", docs, device))
    return [result for original, result, edits in apply(docs, scores, model)]
~~~

Each triple contains the original output, revised output and edit counts.
Both outputs retain document order, use inclusive article-relative word
offsets, and leave relation lists empty. Keep relation extraction on the
[existing two-graph path](../RESIDUAL.md).

To replay the cached comparison, use the following code after training.
Set `PAPERWEFT_ANCHOR_SHA256` to the digest recorded when you fitted the
heads. The scorer sees the gold annotations after prediction. The decoder
accepts only the article ID, tokens and score arrays.

~~~python
import os
from pathlib import Path

import numpy as np

from paperweft.corpus import source_docs
from scibranch.measure import counts, paired
from scientific.anchor import apply, load

work = Path("scientific/work")
ref = work / "reference"
gold = list(source_docs(ref / "data", "dev"))
docs = [{k: d[k] for k in ("doc_id", "sentences")} for d in gold]
paths = (ref / "reader291", ref / "reader1457", work / "sci")
votes = [np.load(p / "validation-f32.npy", allow_pickle=False) for p in paths]
model = load(work / "anchor-model", os.environ["PAPERWEFT_ANCHOR_SHA256"])
before, after, edits = zip(*apply(docs, votes, model))
baseline = counts(gold, before, 2)
print(paired(counts(gold, after, 2), baseline))
~~~

## Validate the deployment and package NER output

The [release command](../anchor_ner.py) compares both decoders on the
same emissions. For each ten-paper chunk it keeps the three matrices
separate until it has measured disagreement, rebuilds the published
three-reader baseline and checks every original span. Each article has
its own repeated-term statistics. The relation graphs are unchanged.

On a fresh CUDA replay at batch size six, the control recovered 5,340
overlapping mentions from 6,927 proposals. The calibrated decoder recovered
5,281 from 6,694. This traded 59 matches for 174 fewer false positives.
It improved overlap F1 on seven papers and exact F1 on nine. The smallest
overlap gain after omitting any one article was 0.002898. The paired
95% interval was [+0.000743, +0.009844] for overlap and [+0.007175,
+0.014917] for exact F1 (4,096 article resamples, seed 27027).

The [validation receipt](../evidence/anchor-validation.json) stores
counts only, with no article text or identifiers. In `per_paper` the
two systems are ordered control then calibrated. Each system has two
triples, overlap then exact. Each triple gives matches, proposed mentions
and reference mentions. The article counts are used to recompute the
decision before packaging. The minimum overlap gain is 0.002, with
at least six article wins, a positive gain on every leave-one-out
comparison and no drop in exact F1. The ten papers have been used in
earlier experiments. The intervals are descriptive and do not measure
performance on the separate competition test set.

Run the following commands from `scientific` after the
[frozen three-reader replay](../EXPERIMENT.md#standalone-ner-replay).
Keep the `$data`, `$old`, `$recipes` and `PYTHONPATH` settings from that
experiment. Copy the SHA-256 printed by the calibration fit to
`PAPERWEFT_ANCHOR_SHA256`. Use your authorized unlabelled input path for
`IE4ML_NER_INPUT`. Each output directory must be new.

~~~powershell
$encoders = @("$old/base", "base", "work/reader3671", "$recipes/ner-recipe.json", "work/new-lock.json")
$settings = @("--taggers", "$old/reader291", "$old/reader1457", "--device", "cuda", "--audit", "work/audit.json", "--calibrator", "work/anchor-model", "--manifest", $env:PAPERWEFT_ANCHOR_SHA256)
python -B -m scientific.anchor_ner $data @encoders work/anchor-validation @settings --phase validation
if ($LASTEXITCODE) { throw "Validation replay failed" }
python -B -m scientific.anchor_ner $env:IE4ML_NER_INPUT @encoders work/anchor-development @settings --phase development --validation work/anchor-validation/receipt.json
~~~

The second command writes `predictions.zip` locally. It requires the
matching validation receipt and a previously eligible three-reader audit.
Use `--phase evaluation` with new authorized evaluation inputs and a new
output directory for the later phase. There is no upload step. The frozen
audit checks historical model identities and scores. For a fresh fit
that differs from the original control, use the independent `extract`
example above and measure it on labelled validation data.

OpenAI Codex assisted with implementation, experimentation, testing and
documentation. The decoder runs locally and does not require a language
model service.
