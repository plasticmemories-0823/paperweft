# Extracting typed relations from machine-learning articles

[IE4ML](https://nfdi4ds.github.io/nslp-sdp-2027/docs/ie4ml_shared_task.html) scores the joint task by typed, partial-match relation F1. A correct edge needs overlapping spans at both ends, matching endpoint types and the right relation. In a phrase such as “the classifier trained on the corpus,” an accurate label alone is of little help if the tagger misses the corpus.

## Interfaces

From the repository root, choose a fresh local directory. The input is the [GSAP-ERE training release](https://doi.org/10.60914/c4c1d-s0587). `data` holds the pinned train and validation files and their vocabulary.

~~~python
from pathlib import Path
from paperweft.corpus import source_docs
from paperweft.links import Links, fit

data = Path("../data")
directory = Path("../models/links")
fit(source_docs(data, "train"), directory)
reader = Links(directory)
~~~

For a document tokenized into sentences, use either interface.

~~~python
relations = reader.predict(sentences, mentions)
entities, relations = reader.joint(sentences, scores)
~~~

The first retains the caller's entities. Each mention is a triple of global token start, inclusive end and label. The second reads one array per sentence with 20 probability columns. The first ten represent entity membership and the other ten the start of an entity, both in `paperweft.corpus.NER` order. Both calls return relations grouped by sentence. An edge uses subject start, subject end, object start, object end and label. All offsets are document-relative and inclusive.

## Model

1. Merge all proposed entity types sharing a boundary into a bit mask. The training documents include 810 raw edge annotations whose two endpoints use identical offsets. A multiply typed span can therefore propose a self-edge. Keep overlapping, nested and adjacent candidates. Within each sentence, pair each span with its next 56 neighbors in boundary order. The training split had at most 52 distinct spans in one sentence.
2. Represent an edge by an unordered boundary pair and a signed class. The sign recovers subject direction. The two symmetric labels, `coreference` and `isComparedTo`, always use text order. A type-pair table learned on the training documents screens the candidate set for each class.
3. [Local features](../paperweft/links_features.py) include sentence shape, endpoint form, acronym agreement, entity distance, overlapping types, mention frequency within this article and punctuation. [Lexical roles](../paperweft/links_cues.py) distinguish cues inside an entity from cues between the two spans, including constructions that coordinate several objects. The model does not use the document identifier.
4. To expose the reader to tagging errors, select each nonempty training sentence with probability 0.38 using seed 1001. On selected sentences drop each boundary with probability 0.16, independently move its endpoints by up to one token and add a distractor per original annotation with probability 0.29. All types assigned to a boundary move together. Surviving relations follow both remapped endpoints. No validation sentence participates in fitting. Set `noise=0` for an unperturbed comparison.
5. Fit independent binary LightGBM classifiers on compatible examples, using 135 rounds, learning rate 0.06, up to 19 leaves and one thread. A class with fewer than four examples on either side uses a smoothed proportion. Pick the strongest direction and label per boundary pair. Rare multi-relation pairs can lose recall. The weights are plain model text checked against the manifest's SHA-256 digests.

The fixed-span decoder accepts the strongest score at 0.23. The joint decoder proposes mentions at 0.15 and splits starts at 0.80. It multiplies the edge score by the largest entity-membership probability within each endpoint. A shared boundary requires the two highest distinct type confidences there. Keep edges at 0.10 and all the endpoint mentions they require. Keep additional unlinked entities from a stricter 0.35 decode, skipping a duplicate of the same type that overlaps a linked span. This allows a strong edge to recover an endpoint overlooked by the stricter tagger.

## Reproduce the checks

Set the numerical-library thread counts to one before running these commands. The first experiment fits on the 80 annotated papers and examines the ten labelled validation papers with either gold mentions or deterministic perturbations. The second uses a saved CPU tagger output in validation document and token order. The `first-f32.npy` file contains 76,423 rows. All measurements are local.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s tests -p test_links.py -q
python -B -m study.links_probe ../data ../runs/links ../runs/mention-check.json --train
python -B -m study.links_joint ../data ../runs/links ../runs/first-f32.npy ../runs/joint-check.json
~~~

Only the official training and validation articles are needed. The local checks do not read the GSAP-ERE test split, the competition development set or the final evaluation inputs. The calling program supplies its own predicted spans or per-token probabilities. No manual correction is applied.

## Validation observations

On the ten labelled validation articles, the CPU tagger snapshot produced these results with the same fitted relation model. Token scores are held fixed. The denominators below count unique predictions and unique references.

| Decoder | Entity F1, overlap | Typed relation F1, overlap | Typed relation F1, exact | Correct overlapping relations |
| --- | ---: | ---: | ---: | ---: |
| Fixed mentions | .66960 | .29546 | .16627 | 940 of 2,552 predicted |
| Confidence-weighted proposals | .67618 | .33165 | .21938 | 1,152 of 3,136 predicted |

The annotated files contain 3,818 edges, or 3,811 after deduplication. Joint decoding raised recall from .24665 to .30228 at nearly unchanged precision (.36834 to .36735). Its relation F1 improvement stayed between .0320 and .0383 when each validation article in turn was left out of the comparison. The joint check also resamples whole articles in 4,096 paired draws. The central 95% of differences was .0247 to .0417. These are descriptive checks. We tried multiple operating points on the same ten documents, one of which accounts for over a third of the gold relations. Local numbers cannot establish a final ranking or a comparison against the organizers' score on a different split.

For two diagnostic controls, the same model reached typed partial F1 .64694 with gold mentions and .38926 with artificial mention errors. The simulated errors are generated independently of the gold edges by the [probe](../study/links_probe.py). The measured joint system remains the relevant end-to-end result.

The reference run fit 37 directional or symmetric heads in 66.9 seconds on one CPU thread. The model directory occupied 10,827,974 bytes. In a single process, fitting and running both validation decoders peaked at 416.7 MiB of working memory. Joint decoding took 4.9 seconds after the tagger scores were available. Machine load and versions affect these times.
