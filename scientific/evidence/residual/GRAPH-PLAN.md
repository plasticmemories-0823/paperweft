# Independent residual-graph test

The document-held-out calibration and fixed dependence rule in PLAN.md did
not qualify. Leave them frozen. This separate decoder uses no calibration
labels and no gate inherited from those experiments. The intervention changes
the candidate graph seen by the relation heads. It does not change a fitted
weight, logit, relation cutoff or document threshold.

## Rationale

On the 80 labelled training articles, 27,702 unordered pairs of annotated
boundaries carry one distinct directed or symmetric relation and only 24
carry two. Use an existing edge as a veto on new contradictory assignments.
The primary ERE graph is broad to recover recall. Low-probability candidates
can also alter each pair's order, apparent distance and nearby entity counts.
A second graph contains only the confirmed standalone NER mentions from
the already selected equal-weight SciBERT extension. Its spans and neighbor
structure can differ from the broad graph.

## Frozen rule

1. Keep every edge in the original two-tagger ERE result.
2. Generate the selected standalone NER mentions using the three equally
   weighted readers, local repetition 0.15, threshold 0.21, boundary 0.80
   and interior support 0.36. Do not mix in joint token heads on this graph.
3. Score these mentions as a separate multi-typed graph with the same two
   contextual relation heads and the original lexical trees. Apply the same
   0.68 neural fraction, endpoint exponent 1.1 and confidence threshold
   0.265. Consider a residual edge only if at least two of the three
   classifiers rank its signed label first among the non-null alternatives.
4. Add the residual edges in decreasing score order. Compare endpoints by
   overlap of the same type. Reject a proposed edge when a relation is
   already present between those mentions in either orientation. Prefer
   an existing linked boundary when the proposed mention matches it.
   Preserve all earlier linked endpoint types. Use the standalone NER
   anchors to fill unlinked mentions. Require every endpoint to be present
   and well formed. No edge can cross a sentence or paper.
5. Report a second-graph-only control, a residual control without the
   two-of-three agreement requirement and the fixed primary result.
   Neither control is eligible. Apply the admission and paired assessment
   of PLAN.md against the prior two-reader result. Do not tune after
   seeing the paper scores. The scientific encoder weights and all
   previous validation choices are fixed.

Use CPU validation caches, with the same resource guards. This experiment
shares the ten labelled papers with prior analysis, so its estimates remain
exploratory. No additional labelled calibration is performed on these papers.
