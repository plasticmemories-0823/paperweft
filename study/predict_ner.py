"""Run only the two entity readers and the article-local phrase decoder."""

import argparse
from pathlib import Path

from study.predict_pairnet import model_args, run
from study.replay_validation import run as replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    model_args(parser, ner=True)
    parser.add_argument(
        "--phase", choices=["development", "evaluation", "validation"], required=True
    )
    args = parser.parse_args()
    if args.phase == "validation":
        args.data = args.source
        replay(args)
    else:
        run(args)
