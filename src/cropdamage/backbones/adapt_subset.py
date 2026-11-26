import argparse
from collections import Counter
from pathlib import Path

from ..io import read_json
from . import adapt
from .pool import build_pool

SUBSET_RULE = ("The step 3 pool restricted to the listed image statuses so the effect of the extra unlabeled images "
               "can be separated from the effect of self supervised continuation itself")


def subset_builder(statuses):
    def build(raw, assignments):
        pool, rows, audit = build_pool(raw, assignments)
        kept = [r for r in pool if r["status"] in statuses]
        audit.update(subset_statuses=sorted(statuses), subset_images_before=len(pool), subset_images_after=len(kept),
                     subset_exclusion_counts=dict(Counter(r["status"] for r in pool if r["status"] not in statuses)),
                     subset_farmers=len({r["farmer_unique_id"] for r in kept}), subset_rule=SUBSET_RULE)
        return kept, rows, audit
    return build


def main(args):
    # The step 3 adaptation loop is reused unchanged and only its pool constructor is swapped
    adapt.build_pool = subset_builder(set(read_json(args.config)["pool_statuses"]))
    adapt.main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--time-budget-minutes", type=float, default=215)
    main(parser.parse_args())
