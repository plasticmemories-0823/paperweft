"""Count relation identities per unordered endpoint pair on training data only."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from paperweft.corpus import source_docs
from paperweft.measure import undirect


def histogram(docs):
    counts = Counter()
    for doc in docs:
        for sentence in doc["relations"]:
            labels = Counter(
                tuple(sorted(((a, b), (c, d))))
                for a, b, c, d, _ in set(undirect(sentence))
            )
            counts.update(labels.values())
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    values = histogram(source_docs(cli.parse_args().data, "train"))
    if values != {1: 27702, 2: 24}:
        raise ValueError("Training pair totals differ")
    print("Relations per unordered training pair", values)
