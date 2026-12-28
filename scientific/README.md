# Scientific encoder extension

PaperWeft can add a token reader trained from the original
[SciBERT model](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1).
The independent reader uses SciBERT's WordPiece vocabulary and scientific
pretraining. It predicts the same 20 token probabilities as the two
ModernBERT readers. Combining scores at the original token positions
lets three encoders vote on the same article despite different word
segmentations.

[Independent retraining](RETRAINED.md) · [Reproduction and inference](EXPERIMENT.md) · [Fixed protocol](PROTOCOL.md) · [Audit](evidence/audit.json)

A [boundary decoder](anchor/README.md) measures disagreement among these
readers. It protects well-supported words, chooses compatible boundaries
and removes some low-confidence proposals. On the same validation inputs
it raised overlap F1 from 0.782762 to 0.787562. This changes NER only.

The [second-graph experiment](RESIDUAL.md) uses these word scores in a
separate proposal step. It leaves the first relation graph intact and
adds compatible edges. On the same ten validation papers, typed overlap
F1 was 0.484574 with that rule and 0.480959 with the original graph.

For the official release of 20 evaluation articles, use the
[paired evaluation entry point](EVALUATION.md).

## Paired experiment

Each row uses all ten labelled GSAP-ERE validation articles. The
deployment replay re-tokenizes the articles from scratch, reloads every
required checkpoint and uses GPU batches of six windows.

| Task and configuration | Partial F1 | Exact F1 | Wins, ties, losses in partial F1 |
| --- | ---: | ---: | ---: |
| NER, original pair | 0.774469 | 0.694723 | Reference |
| NER, equal three-way vote | **0.782762** | **0.708736** | 9, 0, 1 |
| RE+ with typed endpoints, original pair | **0.480959** | **0.418449** | Reference |
| RE+ with typed endpoints, additional reader | 0.479562 | 0.415742 | 3, 0, 7 |

**Direct mixing helped only the standalone NER task.** There were 5,340 partial
matches among 6,927 proposals. The old decoder had 5,254 partial matches
among 6,851 proposals. The 86 extra correct mentions and 10 fewer incorrect
mentions led to an F1 gain of 0.008292. The exact-match count increased by
122. All mention thresholds stayed fixed.

Every single-article omission preserves an NER advantage, from 0.006206
to 0.011328. The 4,096 paired bootstrap draws give a wider 95% interval
of **[−0.000766, +0.013039]**, which includes zero. Earlier decoder selection
also used these ten articles. Evidence on more papers is needed to
establish generalization.

The directly mixed relation graph lost seven matches and made ten fewer
predictions. The effect remained negative under every single-article
omission. The two-graph method therefore retains the original taggers for
the first graph. The standalone scientific inference program continues to
emit only NER entities.

## Do the readers complement each other?

The cache experiment compares the two old training-time probability
tables, one produced in batches of six and the other in batches of eight.
The domain reader alone scored 0.763493 overlap F1. The previous pair
scored 0.774731. Giving the domain reader equal weight with each member
improved that pair to 0.782959. Diagnostic weights of one sixth and one half
gave 0.780620 and 0.779622 respectively. All comparisons use the same local
labels. The [full replay](evidence/replay.json) determines the choice.

## Inspect the evidence

The [frozen design](evidence/frozen.json) records the dataset, code,
reference scores and optimizer settings. [Source metadata](evidence/source.json)
identifies the original model files. The [conversion report](evidence/encoder.json)
records exact equality after converting the retained encoder tensors.
[Window counts](evidence/windows.json) document word coverage. The
[cache comparison](evidence/cached.json) and
[independent recount](evidence/audit.json) provide the paper-paired evidence.
The counts contain no article content or document identifiers.

Only the workshop organizers can determine official scores. The validation
numbers on this page have no competition rank attached.
