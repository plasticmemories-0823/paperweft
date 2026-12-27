# Endpoint consistency amendment

This rule was fixed after reviewing the first graph experiment and before
re-running the corrected decoder. The previous results are historical
comparisons. Reuse their frozen encodings, reference choices and article
order. Recompute decisions and integer counts for this revision.

## Invariant

An edge from one token boundary to itself requires at least two different
entity types on that exact boundary, as stipulated by the joint extractor.
The old decoder could map a two-type self-edge to an overlapping, already
linked span supported by only one type. That removed the second type.

Preserve the entire original relation graph and its linked types. Leave
conflict detection, the ordering of candidates, the vote count and all model
settings intact. For self-edges, use a previously linked alias at a different
boundary only when it already supports the full set of proposed types.
Otherwise retain the proposal's own boundary and both verified types.
Never transfer an unsupported type to a neighboring boundary. A one-type
self-edge proposal is ineligible. Two different endpoints must never collapse
into a single one. Check all original and resulting endpoints before writing.

## Recheck

Use the same ten labelled GSAP validation articles, removing labels before
prediction, on a single CPU thread. Evaluate the original graph and the
corrected graph separately with saved training-time emissions and with
saved measurements from the CUDA re-encoding. Check both diagnostic paths
with integer counts. Keep the original decisions from PLAN.md and
GRAPH-PLAN.md. Re-run maximum matching independently and preserve the
exact original prediction prefix for each sentence. Record any changed
counts. The corrected decoder receives no labels, article-specific exceptions
or parameters fitted to this comparison. No new encoder training or GPU
re-encoding is part of this check.

The development and evaluation archive modes require the original CUDA
execution path and verified sources, plans and assets. A separate local CPU
path can validate stored vectors or retrained controls without claiming
the identity of a new full CUDA run.
