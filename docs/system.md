# PaperWeft at IE4ML 2027

**Task.** Recover typed entities and sentence-local relations from a pretokenized
ML article. The two ranking measures are partial-match entity micro F1 and
partial-match RE+ micro F1. RE+ requires the correct relation, compatible types at
both endpoints and two overlapping spans. The system returns one JSONL record
per document.

## Resources and split boundaries

| Resource | Role |
| --- | --- |
| [GSAP-ERE](https://doi.org/10.60914/c4c1d-s0587) by Otto et al., distributed via BERD | 80 labelled training articles, 551,842 tokens. Fit all task-specific weights. |
| GSAP-ERE `dev.jsonl` | 10 labelled validation articles, 76,423 tokens. Choose checkpoints and decision rules. |
| [GSAP vocabulary](https://github.com/ottowg/gsap-ere/blob/main/vocabulary.json) | Convert released integer token IDs to strings. |
| [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8) | Initial tokenizer, configuration and pretrained weights for both original taggers and both relation encoders. |
| [allenai/scibert_scivocab_uncased](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1) | WordPiece vocabulary and weights for the third tagger. The [conversion checks](../scientific/EXPERIMENT.md#source-and-permissions) verify this separate resource. |
| [IE4ML inputs](https://www.codabench.org/competitions/18734/) | Inference on ten unlabelled development papers or [20 evaluation papers](../scientific/EVALUATION.md) for their respective phases. |

The [asset list](../study/assets.py) and [encoder manifest](../paperweft/windows.py)
pin each download by SHA-256. Training code accepts only the pinned train and
validation files. No GSAP-ERE test labels, external task annotations, retrieval
services or chat model calls enter the prediction pipeline. Each prediction is
generated automatically. No participant edits spans, edges or source text.

The reference runs used PyTorch 2.8.0 with CUDA 12.8, Hugging Face
Transformers 5.14.1 for the encoder, Tokenizers 0.22.2 for word alignment
and Safetensors 0.8.0 for checkpoint serialization. LightGBM 4.7.0 fits
the lexical relation heads. NumPy 2.3.5 handles array processing and
paired sampling. The [environment specification](../requirements.txt)
pins these packages and supporting dependencies. The source release contains
code, model configuration digests and aggregate validation results. The
[offline setup](../README.md) describes how to obtain and verify the assets
separately.

### Development assistance

OpenAI Codex assisted with implementing the models and data checks,
running training and validation jobs, comparing decoder settings, preparing
the submission archive and drafting the documentation. The competition
prediction path is automatic. It receives only document identifiers and
the supplied token sequences after input validation. It uses the frozen
token readers and, for ERE, the joint encoders and relation trees. It does
not call Codex, a chat API or an external retrieval service to predict or
revise annotations.

## Model

1. **Window alignment.** Encode each supplied word with byte BPE, preserving
   punctuation and offsets. Insert sentence separators. Each 384-piece window
   has a central core of up to 302 pieces with up to 40 context pieces at either
   side. Every word belongs to exactly one core per view. Training alternates
   ordinary and shifted partitions. Inference averages the two views, offset by
   151 pieces at the start of each document.
2. **Multi-label tagging.** The first and last subword vectors feed a linear
   layer producing ten membership and ten onset logits. Separate sigmoid outputs
   support multiple types on the same span. Weighted binary cross-entropy uses
   positive weights 2.0 and 1.5 for membership and start respectively. Inference
   subtracts the log weights before the sigmoid. Two independently initialized
   task heads produce a simple average.
3. **Article-local evidence.** Form a weighted mean of the current membership
   probability (85%) and the mean over all occurrences of the same case-sensitive
   token in this paper (15%). Only tokens with at least three characters and a letter qualify.
   Start scores stay unchanged. A low membership threshold forms candidate
   phrases. A start probability of 0.80 splits adjacent mentions. A phrase
   survives independently when one word reaches 0.36 for its own type. The
   NER track uses a fixed 0.21 proposal cutoff and ends here. The ERE track
   also uses the joint reader and calibrates its proposal cutoff on validation.
4. **Joint learning.** A separately fine-tuned ModernBERT predicts both token
   targets and relation classes. For each word a projection compresses the two
   subword vectors into 160 channels. Each endpoint combines the first and last
   compressed words with its type mask. The classifier reads both endpoint
   embeddings, their product and absolute difference, type masks and ten
   geometry features. It predicts a null class or a signed relation label.
   Signs represent direction. The two symmetric classes are always in text
   order. Training pairs must fit entirely within the supervised core.
5. **Gap attention experiment.** The alternative head uses four attention
   heads of 32 channels. The two endpoint embeddings query the intervening
   words. Learned biases encode distances from either endpoint. For gaps
   longer than 32 words we take 32 equally spaced samples, including both ends.
   Adjacent or overlapping spans receive zero extra context. The two heads use
   the same training order, corruption seed and optimization schedule. The
   combined variant averages their tag probabilities and their relation votes.
   We use this average in the reference ERE system.
6. **Tree votes.** A [LightGBM ensemble](links.md) learns signed relation
   labels from span types, sentence geometry, lexical cues and context. The
   relation classifier and tree heads share a deterministic candidate order.
   They consider up to 56 subsequent spans within each sentence. Multiple types
   at one boundary can support a self-edge.
7. **Joint decoding.** For each span pair we mix tree and neural scores and
   choose the strongest non-null signed class. Its score is multiplied by the
   product of the endpoint confidences raised to a calibrated exponent.
   A self-edge needs two different entity types. A retained edge recovers its
   endpoint mentions. Additional overlapping mentions of that type are
   suppressed. All output indices are global, inclusive token offsets.
8. **Second graph.** The [scientific reader](../scientific/README.md)
   contributes one third of the token score for standalone entity
   recognition. We construct another graph on those entities. We keep
   the earlier predictions and add only compatible pairs supported by
   at least two relation classifiers. A self-edge must keep two distinct
   entity types even when an overlapping mention is already linked.
   The [protocol and evidence](../scientific/RESIDUAL.md) describe the
   control, the unsuccessful direct mixture and the two-graph comparison.

## Training and selection

| Encoder | Seed | Batch | Backbone LR | Head LR | Epochs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Token reader A | 291 | 6 | 0.000029 | 0.00052 | 5 |
| Token reader B | 1457 | 8 | 0.000042 | 0.00070 | 5 |
| Joint encoder, each variant | 1847 | 6 | 0.000034 | 0.00065 | 5 |

AdamW uses 8% linear warmup, cosine decay and gradient clipping at 1.0.
On each epoch the joint reader perturbs the mentions in 30% of nonempty
training sentences. It preserves the alignment of surviving endpoints.
Its loss adds relation cross-entropy weighted by 0.48 to the tagger loss.
Small batches with fewer than 64 candidate pairs proportionally reduce that
weight.

Each token reader keeps the checkpoint with the highest single-view partial
entity F1. For joint checkpoints, the first two readers provide fixed entity
candidates. We maximize partial RE+ F1 plus 0.20 times the joint reader's
own partial entity F1. These decisions use the labelled validation papers.

The final [decision grid](../study/check_pairnet.py) contains five tag/phrase
profiles, three mixing weights, four confidence cutoffs and two exponents.
We score each configuration using 70% pooled and 30% mean per-paper F1,
with a relation weight of 1.0 and an entity weight of 0.55. For each held-out
paper a separate diagnostic selects a configuration on the other nine papers.
This checks decision sensitivity after training. Checkpoints and the phrase
decoder were developed on all ten validation papers.

The [reference ERE recipe](results/ere-recipe.json) gives 33% of tag
probability mass to the averaged joint heads and 67% to the two token readers.
It proposes mentions at 0.15 and retains independent peaks at 0.36. It mixes
68% neural and 32% tree votes, with confidence exponent 1.1 and an edge cutoff
of 0.265. The [reference NER recipe](results/ner-recipe.json) keeps the
two-reader tag distribution and uses the separate phrase rule described above.

## Limits and auditability

The model extracts within a sentence. A single boundary pair receives only
one winning relation, which can lose rare parallel relations. A repeated word
can change sense within an article. Pooling gives the local context most of
the weight to limit such errors. Very long input words are represented by
their prefix and suffix while retaining their original token index.

The local scorer deduplicates predictions and uses maximum one-to-one
matching for overlaps. The official platform remains authoritative. Training
with fused AdamW and BF16 can change individual checkpoint values across
environments. Every run creates a fresh recipe tied to its own model digests
and replays the deployment path on the labelled validation articles. Inspect
`validation/review.json`, `validation/recipe.json` and
`validation/replay.json` together when comparing runs.
