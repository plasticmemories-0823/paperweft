# PaperWeft

PaperWeft reads an ML paper and extracts a typed graph of models, methods,
datasets and tasks. For example, the sentence “We trained Atlas on River and
evaluated it on Delta” calls for two different edges from the same model.
PaperWeft learns to distinguish those edges while deciding which words belong
to each entity.

This repository implements both [IE4ML 2027](https://www.codabench.org/competitions/18734/)
tasks. It includes the training code, validation protocol, offline inference
and submission checker. The [system description](docs/system.md) explains the
models and external resources. The [validation report](docs/validation.md)
describes the original system. A [third token reader](scientific/README.md)
helped entity recognition but hurt relation extraction when blended directly.
The [second graph](scientific/RESIDUAL.md) uses its entities to suggest
relationships while keeping all the original edges. For the entity-only task,
[reader agreement](scientific/anchor/README.md) also helps decide which
boundaries to adjust and which low-confidence mentions to drop.

| Frozen deployment replay on GSAP-ERE validation | Overlap F1 | Exact F1 |
| --- | ---: | ---: |
| [Named entities, two original taggers](docs/results/ner-replay.json) | 0.77447 | 0.69472 |
| [Named entities, two original taggers plus SciBERT](scientific/evidence/replay.json) | 0.78276 | 0.70874 |
| [Named entities, protected boundaries](scientific/evidence/anchor-validation.json) | **0.78756** | **0.71941** |
| [Relations with typed endpoints, original graph](docs/results/ere-replay.json) | 0.48096 | 0.41845 |
| [Relations with typed endpoints, two graphs](scientific/evidence/residual/fresh.json) | **0.48457** | 0.41848 |

These are local results on ten labelled validation papers. The encoders
were reloaded and run on the original article tokens. We retained those
CUDA outputs for the paired comparison of the two graph decoders on CPU.
The three-reader NER model found 86 more overlapping mentions and made ten
fewer false detections. It improved overlap F1 on nine of ten papers. The
[paired 95% interval](scientific/evidence/audit.json) for the change includes
zero. Directly blending the same reader into the relation task reduced
overlap F1 to 0.47956. The second graph added 248 relations and 72 matches.
It helped six papers, tied one and hurt three. The [paired 95% interval for
the gain](scientific/RESIDUAL.md#paired-validation) also includes zero.

Compared with the same three readers, boundary calibration made 174 fewer
false detections while losing 59 true matches. It improved overlap F1 on
seven papers. [Per-article checks](scientific/anchor/README.md#validate-the-deployment-and-package-ner-output)
include an independent control replay and a leave-one-out comparison.

On the separate [IE4ML development board](https://www.codabench.org/competitions/18734/#/results-tab)
the entity-only submissions scored 0.8034 with two readers and 0.8102
with three. Those runs covered ten unlabelled competition inputs.
The 28-paper evaluation phase has a separate ranking.

| Goal | Start here |
| --- | --- |
| Rebuild the calibrated boundary model | [Held-out training and NER deployment](scientific/anchor/README.md) |
| Reproduce NER from newly trained checkpoints | [Independent training and inference](scientific/RETRAINED.md) |
| Inspect or replay the frozen NER pipeline | [Original experiment](scientific/EXPERIMENT.md) |
| Compare both relation graphs on your own models | [Joint extraction replay](scientific/RESIDUAL.md#reproduce-locally) |
| Reproduce the original relation or entity control | [Base experiment](#reproduce-the-experiment) |

## Resources and development assistance

PaperWeft uses the [GSAP-ERE corpus](https://doi.org/10.60914/c4c1d-s0587)
and [vocabulary](https://github.com/ottowg/gsap-ere/blob/main/vocabulary.json),
the [ModernBERT-base encoder](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8)
and LightGBM. The NER extension adds [SciBERT](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1)
with its own scientific vocabulary. [Encoder provenance](scientific/EXPERIMENT.md#source-and-permissions)
describes the conversion checks. The [system description](docs/system.md) lists each base resource's
role and the data splits. The [dependency list](requirements.txt) gives
the software versions.

OpenAI Codex assisted with implementation, running and comparing experiments,
testing, packaging and drafting this documentation. The prediction program
processes the supplied tokens with the trained models and writes the results
automatically. It makes no calls to Codex or hosted language models.
Competition annotations are never added or corrected by hand.

```mermaid
flowchart LR
    A[Tokenized article] --> B[Two shifted window views]
    B --> C[Two ModernBERT taggers]
    A --> S[SciBERT word-level scores]
    S --> V[Mean of three readers at each word]
    C --> V
    V --> E[NER phrase boundaries and peaks]
    C --> D[Two-reader mention candidates]
    B --> F[Joint token and pair encoder]
    D --> G[Candidate span pairs]
    F --> H[Directed relation votes]
    G --> H
    G --> I[Lexical tree ensemble]
    H --> J[Confidence-weighted edge selection]
    I --> J
    E --> L[Second set of span pairs]
    F --> M[Check directed labels on those pairs]
    L --> M
    I --> M
    M --> N[Require agreement and reject conflicts]
    J --> N
    N --> K[Original relations plus compatible additions]
```

## Why a phrase needs two thresholds

A tagger may recognize the middle of a phrase with high confidence and hesitate
at its edges. A single cutoff then either trims the phrase or includes weak
fragments elsewhere. We first collect connected words above a lower cutoff.
We keep the whole phrase when at least one interior word passes a second cutoff
for the **same type**. A separate start score can split adjacent mentions.
When a relation strongly supports both endpoints, its endpoints can also survive.

On ten labelled GSAP-ERE validation papers, changing only the mention decoder
with two fixed taggers gave the following local scores.

| Entity decoder | Overlap F1 | Exact F1 |
| --- | ---: | ---: |
| Single threshold | 0.76716 | 0.66720 |
| Phrase peaks | 0.77329 | 0.69479 |
| Phrase peaks and article-local repetition | 0.77473 | 0.69542 |

These rows isolate entity decoding on cached validation outputs. Reloading the
two models and running the complete NER entry point on the same papers gave
**0.77447 overlap F1** and **0.69472 exact F1**. The operating points were
explored on these papers. Final competition scores require separate evaluation
on the organizers' 28 unseen articles.

## Reproduce the experiment

Use Python 3.12 in a clean environment. Install a PyTorch 2.8.0 build suitable
for the machine. The reference runs used CUDA 12.8 with BF16. Commands below
run from the repository root.

```sh
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B -m study.reproduce runs/reference --variant both --dry-run train --fetch
```

The test suite uses synthetic documents. The last command prints the exact
training commands without downloading files or running models. The complete
run uses a fresh work directory and runs one stage at a time. Training a joint
model also prepares the standalone NER recipe. To reproduce only NER, choose
`--variant ner` instead.

```sh
python -B -m study.reproduce runs/reference --variant both --device cuda --temperature 76 train --fetch
```

Training regenerates the task-specific weights and binds the resulting recipes
to local model digests. The [aggregate report](docs/results/contexts.json)
records the reference run. Use your own run's recipes for inference.

GPU temperature control uses `nvidia-smi` for physical GPU 0 and pauses between
batches when the limit is reached. Omit the flag on other configurations.
To run on a CPU, choose `--device cpu` and omit `--temperature`. Full training
on a CPU can take considerably longer. To resume an interrupted experiment,
inspect the printed stage list and run individual commands for missing stages
with fresh output paths. Checkpoints contain weights for inference. Restart
an interrupted training stage from its fixed seed to restore its optimizer
schedule.

### Asset downloads and offline setup

The optional `--fetch` flag requests six public files over HTTPS. The downloader
checks the server certificate, hostname, file size and pinned SHA-256 digest.
It starts each retry at the original public URL. It makes at most three
attempts per file for timeouts, temporary DNS failures, interrupted transfers,
unexpected TLS EOF or HTTP 408, 429, 500, 502, 503 and 504. The usual waits
are one and two seconds. A numeric `Retry-After` can extend a wait to 30 seconds.
Longer or date-based requests stop the download. Certificate failures, size
violations and digest mismatches also stop it immediately. A temporary file
becomes visible at the final path only after verification. An existing file
is checked in place and never overwritten.

If a source remains unavailable or the destination cannot create hard links,
place the public files in these directories manually. Keep the original bytes.

| Directory | Required files | Source |
| --- | --- | --- |
| `runs/reference/data/` | `train.jsonl`, `dev.jsonl` | [GSAP-ERE](https://doi.org/10.60914/c4c1d-s0587) |
| `runs/reference/data/` | `vocabulary.json` | [GSAP vocabulary](https://raw.githubusercontent.com/ottowg/gsap-ere/main/vocabulary.json) |
| `runs/reference/base/` | `config.json`, `tokenizer.json`, `model.safetensors` | [Pinned ModernBERT-base revision](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8) |

The corpus file `dev.jsonl` is **labelled validation**. CodaBench development
documents belong only in the inference step. The first command below verifies
all six local digests without fetching anything. The second runs training
from those verified files after the Python dependencies are installed.

```sh
python -B -m study.assets runs/reference/data runs/reference/base
python -B -m study.reproduce runs/reference --variant both --device cuda --temperature 76 train
```

The expected digests are in [study/assets.py](study/assets.py),
[paperweft/corpus.py](paperweft/corpus.py) and
[paperweft/windows.py](paperweft/windows.py). Keep private task files under
`inputs/` and generated artifacts under `runs/`. Neither login details nor
signed URLs belong in source control.

## Create an upload

For **calibrated NER**, follow the [boundary decoder instructions](scientific/anchor/README.md#validate-the-deployment-and-package-ner-output).
For **three-reader NER**, follow the [paired audit and NER entry point](scientific/EXPERIMENT.md#standalone-ner-replay).
For **two-graph ERE**, the [relation entry point](scientific/RESIDUAL.md#reproduce-locally)
supports `validation` and `tokens` with independently trained checkpoints.
The archive modes check the exact weights, recipes, source files and
evidence used in our original CUDA replay. The repository contains no
trained weights.

For that original ERE run, start in `scientific` with the environment,
`$old` directory layout and `$readers` arguments from the relation example.
Point the model directories at the original checkpoints. Place the
organizer's 28-paper input under `inputs` at the repository root.

```powershell
$models = @("$old/base","$old/links",'work/base','work/sci','../docs/results','evidence/frozen.json')
python -B -m residual.run evaluation ../inputs/ie4ml-evaluation-input.jsonl @models work/final-ere @readers --device cuda --evidence evidence
```

### Reproducing the original controls

The following commands run the **two-reader NER control** and
**single-graph ERE control** from the repository root.

Supply the unlabelled input ZIP or JSONL from the relevant CodaBench phase.
These examples use the entity-only decoder for NER and the joint decoder
for ERE. The joint variant must match the training run. Choose a fresh output
directory for each phase.

```sh
python -B -m study.reproduce runs/reference --variant ner --device cuda --temperature 76 predict development inputs/ie4ml-development-input.jsonl runs/dev-ner
python -B -m study.reproduce runs/reference --variant ner --device cuda --temperature 76 predict evaluation inputs/ie4ml-evaluation-input.jsonl runs/final-ner
python -B -m study.reproduce runs/reference --variant both --device cuda --temperature 76 predict evaluation inputs/ie4ml-evaluation-input.jsonl runs/final-ere
```

Each command verifies the trained weights against the validation recipe,
checks the input envelope and produces three files.

* `predictions.jsonl` preserves the input article order, sentence boundaries
  and original tokens.
* `predictions.zip` contains that single file at the archive root. Submit to
  the matching track and phase. NER intentionally uses empty relation lists.
* `receipt.json` records the input and output digests, model identities,
  operating points and execution settings.

The code rejects nonempty annotations, duplicate document IDs, mismatched
phase sizes, offsets outside the sentence, unknown labels and edges with
missing endpoints. It makes no submission or login requests. Keep the
organizer inputs and predictions out of the public repository.

## Where to look

* [Token windows](paperweft/windows.py) assign one supervised core to each
  input word while retaining context on both sides.
* [Phrase selection](paperweft/mentions.py) pools repeated words within a
  single paper and retains high-confidence phrases.
* [PairNet](paperweft/pairnet.py) predicts directed relation classes from
  the word representations, span geometry and endpoint types.
* [Relation trees](docs/links.md) describe the complementary CPU model and
  earlier fixed-mention experiments.
* [Validation](study/check_pairnet.py) searches a declared grid and checks
  the selected recipe with the same decoder used for uploads.
