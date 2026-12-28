# Recovering typed relations with a second mention graph

On ten labelled GSAP-ERE validation papers, retaining the original
relations and adding compatible predictions from a second graph raised
typed overlap F1 from **0.480959 to 0.484574**. The model found 72 more
matches while proposing 248 more relations. Recall rose and precision fell.
Exact F1 was essentially unchanged. This is an internal comparison on
papers used in earlier model selection. It establishes neither a leaderboard
score nor an improvement on unseen papers.

Revision 2 fixes how overlapping aliases are selected for self-edges.
It was tested by decoding both sets of saved vectors again on CPU.
The ten sets of article counts matched the earlier version for the
original and selected graphs. The encoding stage was shared. This
comparison does not imply identical prediction files or a second GPU run.

## How the second graph helps

The [original experiment](EXPERIMENT.md) replaced the word scores used
by the joint extractor with an equal mixture of three readers. That gave
0.479562 on a full replay. In the new decoder, the original extractor
keeps its two taggers, relation heads, probabilities and thresholds.
Every original edge survives. The additional reader can suggest new
edges only through a separate graph.

1. Keep the higher-recall graph from the original extractor. Its taggers
   and context encoders vote on candidate spans.
2. Build a second graph from the three-reader standalone entity detector.
   Use the existing 0.15 repeated-word weight, 0.21 membership cutoff,
   0.80 start cutoff and 0.36 within-phrase peak. A different set of
   mentions changes neighbor counts and distances in pair features.
3. Recompute scores for these **new** pairs using the original trees
   and two contextual classifiers. Both neural classifiers average their two
   window views. Use the original mixture of 68% neural and 32% tree
   scores, weight the result by the endpoint product raised to 1.1
   and require a score of at least 0.265. At least two classifiers
   must rank the same directed label first among non-null alternatives.
   Their errors can be correlated.
4. Process extra edges from high to low confidence. A typed overlap at
   both endpoints of an existing relationship vetoes a new edge in
   either direction. Reuse a compatible linked span when possible, keep
   the earlier endpoint types, and include independent unlinked mentions.
   Every edge stays inside its sentence.
5. A self-edge needs two distinct entity types at a single boundary.
   If a proposed self-edge has two types at token 0 and an existing
   mention at tokens 0–1 supports just one of them, both endpoints stay
   at token 0. The wider mention keeps its original types. The check
   runs during graph fusion and again before any local output is written.

The training split supports the veto. Among unordered pairs of annotated
boundaries, 27,702 have one distinct relationship and 24 have two.
Symmetric duplicates count once. The veto can miss rare valid second
relationships. [Pair counting](source/residual/pairs.py) reproduces the
histogram.

## Paired validation

The training cache uses a different batch size for one reader. The
second set of vectors came from reloading all five neural checkpoints on
CUDA and re-encoding the same 76,423 words in batches of six. The two
graphs share the context vectors. For this revision the lexical trees
and relation heads were rerun on CPU with each set of saved vectors.
Compare variants within each encoding.

| Encoding | Graph | Matches | Proposed | Gold | RE+ overlap F1 | RE+ exact F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cached | Original | 1,584 | 2,781 | 3,811 | 0.480583 | 0.418083 |
| Cached | Original plus second | 1,657 | 3,029 | 3,811 | 0.484503 | 0.418129 |
| Saved CUDA vectors | Original | 1,585 | 2,780 | 3,811 | 0.480959 | 0.418449 |
| Saved CUDA vectors | Original plus second | 1,657 | 3,028 | 3,811 | **0.484574** | **0.418482** |

With the saved CUDA vectors, precision went from 0.570144 to 0.547226 and recall
from 0.415901 to 0.434794. Exact matches increased from 1,379 to 1,431.
The ERE output's entity overlap F1 rose from 0.772060 to 0.782753.
The standalone NER result remains a separate experiment.

Six papers improved, one tied and three declined. Omitting one article
at a time from the pooled counts gave a gain of 0.001481 to 0.004767.
These omissions reuse the predictions. The paired bootstrap interval
for the improvement with 4,096 whole-article resamples and seed 7121 was
**[−0.001534, +0.010759]** at 95%. It includes zero. The data support
a candidate for further testing, with substantial uncertainty.

The [analysis plan](evidence/residual/PLAN.md) required gains of at least
0.001 against the matched control and prior full replay, at least six
article wins, positive changes under all article omissions and at most
0.005 loss in exact F1. The [second-graph plan](evidence/residual/GRAPH-PLAN.md)
kept those criteria and declared two diagnostic controls. The
[self-edge amendment](evidence/residual/REVISION.md) fixed the endpoint
rule before measuring the revised predictions. The following comparisons
use 3,811 reference relations each. The first four rows are archived
controls. The last two were recalculated with the revised code.

| Other training-cache comparisons | Overlap hits | Exact hits | Proposed | RE+ overlap F1 | RE+ exact F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct third-reader mixture | 1,579 | 1,369 | 2,773 | 0.479648 | 0.415857 |
| Agreement on the original graph | 1,607 | 1,394 | 2,902 | 0.478773 | 0.415314 |
| Lower relation cutoff alone | 1,637 | 1,418 | 3,032 | 0.478445 | 0.414438 |
| Logistic correction held out by paper | 1,689 | 1,442 | 3,239 | 0.479149 | 0.409078 |
| Second graph alone | 1,561 | 1,346 | 2,823 | 0.470606 | 0.405788 |
| Both graphs without the consensus rule | 1,658 | 1,430 | 3,031 | 0.484654 | 0.418006 |

Only the logistic correction was trained on nine of the ten labelled
validation articles per fold. It predicted the omitted article once.
It failed the criteria and was discarded. The earlier base model choices
had already used the ten papers. The last two rows were diagnostics only.
Removing the agreement rule had a slightly higher cached overlap score,
but it was ineligible by design. The selected decoder has no added fit
on these labels.

## Reproduce locally

Start with the ["Prepare a new control" and "Train the additional reader"
sections](RETRAINED.md). Run the commands below from the same PowerShell 7
session in the scientific directory. The source package contains no
papers, model parameters, validation vectors, credentials or submissions.
The unit tests and audit also run independently of model training. They
use the project dependencies, the two source directories on PYTHONPATH
and the checked-in evidence. Keep the original source files in LF format.

~~~powershell
python -B -m unittest discover -s source -p 'test_residual*.py' -v
python -B -m residual.audit evidence/residual
python -B -m residual.pairs "$old/data"

$models = @("$old/base","$old/links",'work/base','work/sci',$recipes,'work/new-lock.json')
$readers = @('--taggers',"$old/reader291","$old/reader1457",'--contexts',"$old/pair1847","$old/gap1847")
python -B -m residual.run validation "$old/data" @models work/graph-validation @readers --device $device

$sample = '{"doc_id":"sample","sentences":[["We","trained","Atlas","on","River","."]]}'
[IO.File]::WriteAllText("$PWD/work/graph-example.jsonl",$sample+[char]10,[Text.UTF8Encoding]::new($false))
python -B -m residual.run tokens work/graph-example.jsonl @models work/graph-sample @readers --device cpu
~~~

Use a new destination each time. Set the device to CPU from the beginning
of retraining for a CPU-only run. The launch check asks for 3,900 MiB
of free RAM before starting the encoders. CUDA additionally checks the
BF16 capability, temperature, free memory and activity of device 0.
The run pauses below 2,500 MiB of free RAM. A busy or hot device can
delay or stop a run.

Validation reads the ten labelled papers from the public training release,
strips the annotations before inference, then writes the two sets of counts
and scores to **metrics.json**. The independent assignment scorer and the
original maximum matching scorer must agree on every paper. The tokens
entry point reads local UTF-8 JSONL with unique article identifiers and
tokenized sentences. It writes **local-graph.jsonl** and a research record.
Neither option creates a competition ZIP. A newly trained control may
select different relation limits in the original grid. Keep the new
control and its second graph together for comparison. Retraining uses
the existing 80 training articles and the same ten labelled validation
articles. It adds no learned parameters to the relation decoder.
Preserve the newly generated pair of recipes and training lock. Results
can differ with the training run, accelerator and numerical precision.

The separate [staged replay](source/residual/replay.py) is for auditing
the original frozen model files. Its cached mode reads the training-time
arrays. Its fresh mode consumes the arrays from the original full CUDA
encoding. Both modes run the graph and both matching algorithms on CPU.
The file names cached.json and fresh.json record this distinction in the
evidence. Anyone with their own retrained checkpoints should use the
validation command above to produce a new independent result.

The development and evaluation modes are for the authors' original CUDA
path only. They require the original validated model, matching NER and
relation evidence, all three plans and the reviewed module versions.
The original PaperWeft parser accepts the task's ZIP or JSONL input and
requires 10 or 28 documents respectively. For the released set of 20
evaluation papers use the [paired driver](EVALUATION.md). A
synthetic evaluation tested a mixed order of 28 articles in chunks of
10, 10 and 8, plus rejection of 27 and 29. That test simulated the neural
emissions and the device and used the real decoder, checks and ZIP writer.

## Evidence

- [Cached results](evidence/residual/cached.json) and [CUDA-vector replay](evidence/residual/fresh.json)
  include the per-paper triples in the order matches, predictions, references.
- [Re-encoding record](evidence/residual/encoding.json) gives the model
  and feature digests. It also records the computational resources used.
- [Independent assignment](evidence/residual/recount.json) agreed on 320
  count triples across two sets of vectors, four graph variants, four
  metrics and ten articles. The selected graph had 222 self-edges, all
  with at least two distinct types at the same span.
  It confirmed preservation of all 2,780 original relations and found
  no duplicate pairs in the new output.
- [Earlier comparisons](evidence/residual/history.json) retain integer
  counts for the previous graph, diagnostic baselines and held-out folds.
- [Source identities](evidence/residual/drivers.json) cover the graph
  policy, inference driver, replay, scoring and their project dependencies.
- [Audit code](source/residual/audit.py) recomputes the decisions from
  the integer records and verifies their digests. This is an audit of
  the archived experiment. A new training run has its own measurements.

OpenAI Codex assisted with implementation, experimentation and documentation.
