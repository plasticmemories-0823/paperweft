# Scientific vocabulary and word-level ensembling

This branch tests whether a scientific encoder adds a useful third vote to
the two existing PaperWeft taggers. It is independent of the earlier
auxiliary phrase-head experiment. All measurements refer to the same ten
labelled GSAP-ERE validation articles. The [protocol](PROTOCOL.md) fixes
the criterion for each task. The source bundle excludes article text,
neural parameters, token caches and predictions.

## What stays fixed

The existing PaperWeft task head maps the first and last contextual
subword vectors of each token to ten typed membership logits and ten start
logits. Both logits and the weighted training loss use the base implementation.
SciBERT substitutes a different vocabulary and a different encoder. The
window table carries three special-token markers beyond the SciBERT
vocabulary. Before embedding, the new encoder maps those markers to
SciBERT's classification, separator and padding symbols. Original word
coordinates survive empty tokens and long subword sequences.

The two prior taggers retain equal weights. Their average contributes two
thirds of the word score and the added SciBERT tagger contributes one third.
The entity decoder uses the existing thresholds. The joint extractor uses
the same context encoders, lexical trees, relation weights and mention
thresholds as its original control.

## Source and permissions

The [model](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1)
comes from AllenAI. See [Beltagy, Lo and Cohan](https://aclanthology.org/D19-1371/),
the [project license](https://github.com/allenai/scibert/blob/master/LICENSE.txt)
and the [model licensing discussion](https://huggingface.co/allenai/scibert_scivocab_uncased/discussions/1).
The original models and code are covered by Apache 2.0 according to that
discussion. Use the canonical model source for downloads.
[The GSAP-ERE training release](https://doi.org/10.60914/c4c1d-s0587)
supplies the training and validation articles. The underlying PaperWeft
README documents the other models and dependencies. OpenAI Codex assisted
with code, experiments, verification and documentation.

The downloader reads only the public metadata for that revision, its
vocabulary, configuration and original PyTorch model. The converter checks
the file digests before using PyTorch 2.8's CPU weights-only loader. It
verifies all 208 tensors, including the vocabulary ties, data types,
finite values, key set, shapes and storage sizes. The original 74 dense
column-major matrices are made row-major by a value-preserving copy.
The converter stores only 197 encoder tensors and compares each tensor
with the original after reloading the safetensors file. It runs no model
repository code.

## Run in a clean directory

Use the same environment and versions as PaperWeft. Run these commands in
the checkout's `scientific` directory. This audit uses the original model
digests. Use [independent retraining](RETRAINED.md) to test fresh weights.
The original layout names follow the public PaperWeft training commands.
The data directory contains only the pinned labelled training and validation
files and the vocabulary. The recipe directory contains both recipe files
and both replay summaries for the prior frozen model. Run from the directory
containing this guide. The hardware monitor uses physical GPU 0, an NVIDIA
CUDA device supporting BF16 and a working `nvidia-smi`.

~~~powershell
$project = (Resolve-Path ..).Path
$old = Join-Path $project 'runs/reference'
$data = Join-Path $old 'data'
$recipes = Join-Path $project 'docs/results'
$env:PYTHONPATH = "$PWD/source;$project"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

python -B -m unittest discover -s source -p 'test_sci*.py' -v
python -B -m scibranch.assets base
python -B -m scibranch.convert base work/encoder
python -B -m scibranch.wordpiece $data base work/windows
$common = @($data,'base','work/encoder','work/windows','PROTOCOL.md',$recipes,'work/new-lock.json','work/reader3671')
python -B -m scibranch.train @common --device cuda --freeze
python -B -m scibranch.train @common --device cuda
~~~

Use fresh paths. The study accepts only the two labelled GSAP-ERE splits
using their exact published checksums. The lock binds the software, both
recipes, data identity and the optimizer settings. Training reads labels
only from the training windows. The fourth epoch is saved before any
validation emissions are computed.

## Paired comparisons

The design compares both methods on shared validation documents and the
same set of prior reader weights. The route marked `cached` uses old
training-time tables. The route marked `replay` rebuilds the views and
reloads all taggers and both trained context readers. The script validates
their digests against the selected reference recipes before inference.

~~~powershell
$check = @($data,"$old/base","$old/links",'base','work/encoder','work/windows','PROTOCOL.md',$recipes,'work/new-lock.json','work/reader3671')
$models = @('--taggers',"$old/reader291","$old/reader1457",'--encoders',"$old/pair1847","$old/gap1847")
python -B -m scibranch.assessment cached @check work/cached.json @models --device cpu
python -B -m scibranch.assessment replay @check work/replay.json @models --device cuda
python -B -m scibranch.audit work/new-lock.json work/reader3671 work/cached.json work/replay.json work/audit.json
~~~

The final audit cross-checks the original control counts exactly. This is
a check on the original deployment. Retraining the prior models can change
their hashes and achieved scores. When using retrained prior models, keep
each model paired with its newly generated recipes and replay summaries.
The fixed-control audit rejects changes to the original counts.

The evaluation records article-level triplets of true positives, predicted
count and reference count, without text or article identifiers. The separate
audit reconstructs all clustered intervals from those integer triplets
using exact fractions and an independent percentile implementation. Only
the fixed one-third vote with freshly reloaded weights can qualify for
deployment. See the paired results and decision in the evidence directory.

## Standalone NER replay

From the same directory, run this check with the labelled validation data.
The reader strips labels before scoring. The metric code receives them
separately. This command writes only the local validation receipt.

~~~powershell
python -B -m scibranch.ner $data "$old/base" base work/reader3671 "$recipes/ner-recipe.json" work/new-lock.json work/ner-replay --taggers "$old/reader291" "$old/reader1457" --phase validation --device cuda --audit work/audit.json
~~~

Only an NER branch that passes the paired audit is eligible for the
unlabelled input path. A participant may then replace `$data` with the
organizer's authorized input ZIP, change the phase to `development`
and specify another unused output directory. The 20-paper evaluation
release uses the [paired driver](EVALUATION.md). The command
builds and validates a ZIP locally. No part of this code uploads a file.
The ERE command, tree weights and relation models remain unchanged.
