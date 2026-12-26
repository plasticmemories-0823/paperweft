# PaperWeft with a domain-trained word reader

Fixed on 26 December 2026, before fitting the scientific encoder.

## Question

Can a third encoder with a scientific vocabulary recover mentions that the
two general-domain readers miss, while preserving typed relation quality?
Both tasks have separate admission criteria. The earlier phrase-head trial
reduced overlap F1 in both tasks. This trial keeps the original task model.

## Frozen design

* Use only the GSAP-ERE training split for gradient updates. It contains
  80 articles and 551,842 supplied tokens. The ten previously used labelled
  validation articles have 76,423 tokens. Earlier choices of thresholds and
  base readers used this split. Its scores are descriptive.
* Add the [uncased SciBERT encoder](https://huggingface.co/allenai/scibert_scivocab_uncased/tree/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1)
  from AllenAI. Validate the original Hugging Face metadata, all tensors,
  and vocabulary. Retain only the encoder weights. Use a BERT normalizer,
  its original fixed WordPiece vocabulary, and the original supplied words as
  prediction units. An empty normalized token uses the unknown symbol.
* Keep PaperWeft's 384-piece windows and 40-piece margins. Use shifts 0
  and 151 in alternation. Each supervised word appears exactly once per epoch.
  Encode both views at inference and average probabilities at the word level.
  Only sentinel IDs change between the packed tables and encoder inputs.
* Keep the original 20 independent word-membership and start-position logits,
  endpoint pooling, positive class weights, probability correction, dropout
  of 0.16, learning rate schedule, AdamW hyperparameters and gradient clipping.
  Set seed 3671, training batch size six, learning rate 0.000029 for the
  backbone and 0.00052 for the head. Use the **fourth and final epoch**.
  Weight checkpoints do not depend on the validation scores.
* Average the old ensemble at weight two thirds and SciBERT at one third.
  Make no changes to mention filtering, repetition pooling, the relation
  votes or any threshold. All control weights and both recipes come from
  the frozen two-reader model. No competition documents or feedback, external
  task labels, pseudo-labelling or data-dependent adaptation enter this trial.
* Compare on the same labelled validation articles, beginning with the cached
  validation arrays. Separately reload all required weights on the raw article
  tokens. Use CUDA BF16, batch size six, one process, and ten articles per block.
  The reloaded comparison governs any recommendation. The old score targets
  are 0.7744693396226415 NER and 0.4809588833257472 typed relation overlap
  F1. Report discrepancies between those figures and the reloaded control.
* Compute micro F1, exact F1, wins and losses by article, omit-one pooled
  differences, and a paired percentile interval with 4,096 resamples of
  entire articles and RNG seed 7121. Track NER partial F1 separately from
  typed-endpoint relation partial F1 (RE+).
* A track can advance only when its reloaded primary candidate gains **at
  least 0.001** against the same-run control and the earlier published control,
  wins on **at least six of ten** papers, retains a positive pooled gain
  after **every** single-paper omission, and loses no more than **0.005**
  exact F1. A failed track keeps its original reader ensemble. A confidence
  interval crossing zero must be called out. The ten papers cannot establish
  performance on unseen documents.
* For diagnosis only, report the new reader alone and with weights one sixth
  and one half on cached NER emissions. These runs cannot enter the selection
  rule. Keep exact model files and article-specific arrays private. Publish
  no corpus rows, restored parameters or task inputs through this experiment.

## Provenance

SciBERT is described by [Beltagy, Lo and Cohan (2019)](https://aclanthology.org/D19-1371/).
The original repository carries [Apache 2.0](https://github.com/allenai/scibert/blob/master/LICENSE.txt).
The authors' [licensing discussion](https://huggingface.co/allenai/scibert_scivocab_uncased/discussions/1)
addresses the original models. This branch reuses the PaperWeft software stack.
OpenAI Codex assisted with design, implementation, experiments and reporting.
