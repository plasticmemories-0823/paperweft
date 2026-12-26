# Validation report

All scores on this page use the **ten labelled GSAP-ERE validation articles**.
They contain 6,717 annotated entities and 3,811 distinct relations after
deduplication. The organizers' CodaBench development documents and 28 final
evaluation articles have separate roles. No score here describes a leaderboard
position, a test-set result or a prize.

## Entity boundary experiment

We held the two token readers fixed. A single threshold of 0.35 and a start
threshold of 0.80 gave a useful control. The phrase decoder begins at 0.21
and keeps the phrase when its type reaches 0.36 anywhere inside it. The final
row first mixes in 15% of the article-local repeated-token score. The last two
columns count papers where that row improves over the first row.

| Rule | Overlap F1 | Exact F1 | Overlap wins | Exact wins |
| --- | ---: | ---: | ---: | ---: |
| Single threshold | 0.76716 | 0.66720 | — | — |
| Phrase peaks | 0.77329 | 0.69479 | 10/10 | 10/10 |
| Phrase peaks with repetition | 0.77473 | 0.69542 | 10/10 | 9/10 |

Omitting any one paper leaves the last row ahead by 0.00627 to 0.00850
in pooled partial F1. The corresponding command in
[the experiment runner](../study/reproduce.py) writes `mention-check.json`
with the raw hit, prediction and reference counts. These thresholds were
explored on the same ten papers.

The [deployment replay](results/ner-replay.json) rebuilt the token tables and
reloaded the trained models. It found 5,254 overlapping and 4,713 exact matches
among 6,851 proposed mentions. This gives **0.77447** overlap F1 and
**0.69472** exact F1. The cached probe used training-time batch sizes of six
and eight for its two readers. The replay uses batches of six for both.
Mixed-precision results can differ slightly across executions. We report the
replayed scores separately so the cached comparison can be checked directly.

## Joint extraction experiment

The control uses the two token readers and relation trees. Each joint run
keeps those three components and adds one or both contextual relation heads.
Early stopping and decoding use the same criteria across variants.

| Decoder | Entity F1, overlap | RE+ F1, overlap | Entity F1, exact | RE+ F1, exact |
| --- | ---: | ---: | ---: | ---: |
| Two token readers and trees | 0.76822 | 0.44567 | 0.67771 | 0.37652 |
| Plain joint encoder | 0.76978 | 0.47317 | 0.69699 | 0.40703 |
| Joint encoder with gap attention | 0.77243 | 0.47995 | 0.69987 | 0.41224 |
| Average of both joint encoders | 0.77220 | 0.48058 | 0.69962 | 0.41808 |

The entity-only and joint decoders use different rules. A supported relation
can restore a low-confidence endpoint in the joint output. The separate
entity-only track keeps independent phrase peaks and emits empty relation
lists.

### How stable is selection?

For each of the 120 configurations per model we record true positives,
predictions and gold counts by paper and metric. The pooled score uses their
sums. We repeat selection using nine papers at a time and evaluate the
decision rule on the omitted paper. We also draw 4,096 paired bootstrap
samples of whole articles, with replacement and seed 23117. This captures
variation across these particular articles. Earlier checkpoint selection
and phrase design used all ten papers. The estimates are descriptive.

The plain head's pooled RE+ improvement over the control is 0.02750 and
all ten articles improve. The middle 95% of the paired differences runs
from 0.01910 to 0.04124. When decision rules are reselected on the other
nine papers the pooled RE+ score is 0.46421. That version improves on nine
papers.

The gap head improves on the same control by 0.03429 RE+ F1 and wins on
all ten papers. Its paired interval is 0.02256 to 0.04329. After reselecting
the decoder on nine papers at a time, pooled RE+ is 0.46840 with eight
per-paper wins. In the 24 settings with fixed candidate spans, gap attention
beats the plain encoder 24 times with a median RE+ gain of 0.00461.
Across all 120 settings the gap model wins 118 times. Both runs use seed
1847, identical training pairs by epoch, the same optimizer, the same five
epochs and the same early stopping rule. In both runs the selected
checkpoint is from the last epoch. These controlled comparisons are evidence
for the added context on this sample. They do not estimate test performance.

We chose the **two-head average** for joint extraction. The increase over
gap attention alone is small at the selected operating point. The difference
is clearer when one paper at a time is left out of decoder selection.
The average reaches 0.47471 RE+ F1, compared with 0.46840 for gap attention
and 0.46421 for the plain model. With fixed entities, the average wins all
24 paired settings against the plain model. It wins 119 of 120 over all
profiles. Its selected operating point improves on the tree control on ten
papers, with a paired interval of 0.02369 to 0.05040. The
[aggregate report](results/contexts.json) contains the counts of winning
settings and the bootstrap endpoints.

The final [joint replay](results/ere-replay.json) started again from the raw
validation tokens and frozen weights. Of 2,780 predicted relations, 1,585
matched typed endpoints and a relation label under partial matching.
Precision was 0.57014, recall was 0.41590 and **RE+ F1 was 0.48096**.
The same configuration reached 0.41845 exact RE+ F1. As in the entity
experiment, the deployed batch size was six for all neural models.

### Reproduce the comparison

The complete training run with `--variant both` builds both checkpoints
and evaluates their average. To compare the individual heads without
training either of them again, run these additional commands from the
repository root, using the same work directory.

```sh
python -B -m study.check_pairnet runs/reference/data runs/reference/links runs/reference/plain --taggers runs/reference/reader291 runs/reference/reader1457 --encoders runs/reference/pair1847 --peak --consistency 0.15
python -B -m study.check_pairnet runs/reference/data runs/reference/links runs/reference/gap --taggers runs/reference/reader291 runs/reference/reader1457 --encoders runs/reference/gap1847 --peak --consistency 0.15
python -B -m study.context_report runs/reference/plain runs/reference/gap runs/reference/validation runs/reference/comparison.json
```

The comparison command checks the upstream readers, relation weights, baseline,
metric order and every grid row before comparing scores. In 24 of the 120
configurations, the joint model has zero influence on the proposed entity
spans. Those 24 comparisons isolate the effect on edge scores with the same
entities, lexical trees, mixture weights and confidence cutoffs. These are
paired settings on a shared evaluation sample.
