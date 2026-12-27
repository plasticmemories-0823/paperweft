# Local relation study with two separate estimands

Frozen before computing any new candidate score on 26 December 2026.

## Reference and scope

Use only the public GSAP-ERE 80 training papers, the 10 labelled development
papers and their previous model artifacts. Never read a competition input.
The ten labelled papers were used for earlier checkpoint and decoder selection.
This is an internal comparison. It cannot establish performance on new articles.
The existing cached two-reader control reproduces 1,584 matches among 2,781
predictions and 3,811 distinct relations, for 0.48058252 typed overlap F1.
The full CUDA control was 0.48095888. A simple one-third SciBERT mixture reduces
the cache score to 0.47964763. Both are held fixed.

The original diagnostic counted 718 missed reference relations without both
proposed typed endpoints, 554 with a different top label and 466 suppressed by
multiplying the winner by endpoint confidence. Reachable matches in that
diagnostic can compete for the same prediction. It describes failure modes
without assigning separate one-to-one credits.

## Experiment A. Fixed evidence from two proposal charts

Generate the original and one-third SciBERT proposal charts using unchanged
typed mention and relation models. Preserve the original candidate spans and
winner. Look for a second-chart edge with the same label, direction and
overlapping typed endpoints. Match undirected relation types in either order.
Where both views agree, use the mean of their relation scores. For each chart
replace the product of endpoint peaks with the geometric mean of that product
and the smaller peak. This interpolates between independent endpoint errors
and perfectly dependent errors. Leave unsupported proposals unchanged. Apply
the original exponent and 0.265 cutoff. No new fitting on the ten papers.

## Experiment B. Document-disjoint calibration

Fit a structural prior from the 80 training documents without lexical content.
Count the signed relationship between typed candidates. Condition on the
pair of type masks and the topology of their spans with eight observations
of smoothing at each level. Keep the same prior throughout all folds.

Retain the two highest non-null labels per original proposal pair when their
raw model vote is at least 0.02. Predict the probability that the edge matches
a typed reference. Use the original weighted confidence as a log-odds offset
and a single ridge-penalized logistic correction. Features include probability
agreement between relation heads, uncertainty over labels, compatible
cross-chart evidence, scientific word scores, support for each endpoint from
other edges, span geometry, structural label priors and label indicators.
Use fixed feature scales. No text strings, document identifiers, absolute
positions, article indices or evaluation references enter the feature vector.
Training labels use compatible one-to-one typed matches, with original score
priority when several candidates overlap a reference.

Every held-out prediction comes from a correction trained on the other nine
whole articles. Give each article a per-row weight proportional to the
inverse square root of its candidate count. Normalize weights to sum to one.
Use mean logistic loss plus 0.001 times half the squared coefficient norm,
with a free intercept. Keep the best corrected label for each original pair.
Use a fixed cutoff of 0.24, about half the historical typed overlap F1.
Use the same cutoff for the uncalibrated ablation to isolate the correction.
Also report the calibrated system at the original cutoff. Neither ablation
may be promoted. No choice among settings uses the fold scores.

This separates calibration-set effects from the frozen comparison. The base
model and threshold choices had already used these articles. Document
exclusion concerns only the added logistic layer. For a qualifying result,
refit that single layer on all ten labelled papers for local deployment.
Never present an in-sample score of that refit as validation performance.

## Review rule

For both experimental candidates, compare pooled typed-endpoint relation
partial F1 against the previous cached run AND the old CUDA replay. Require
a gain of at least 0.001 against each, positive changes on six or more
papers, positive changes after omitting any one paper from the pooled
comparison, and no loss greater than 0.005 in exact typed relation F1.
Report NER, precision, recall, paper counts and the percentile interval
from 4,096 paired article resamples with seed 7121. Omissions and bootstrap
reuse held-out predictions and do not repeat training. An interval spanning
zero must be disclosed. If both qualify, prefer the option with no new
validation fitting unless the fold-calibrated gain exceeds its gain by
at least 0.003. Failing methods remain unselected. A fresh full-model
deployment check requires separate resources and authorization.

## Resources

Single CPU thread, below-normal priority, no GPU, no external services.
Check available physical memory at article boundaries, before heavy stages
and within the numerical fit. Pause heavy work below 2,300 MiB. Record
wall time, process CPU time and peak working set. Keep raw charts, label
arrays, fold scores by candidate and fitted parameters private.
