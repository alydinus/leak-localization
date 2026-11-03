"""Train / validation / test assignment by recording group (topology x leak type).

Windows from one recording are strongly correlated, so splitting by window would leak
test information into training. Groups are fixed in the config so the split never
changes between runs.
"""
from __future__ import annotations

import pandas as pd

SPLITS = ("train", "val", "test")


def assign_split(catalog: pd.DataFrame, split_cfg: dict) -> pd.DataFrame:
    lookup = {}
    for name in SPLITS:
        for group in split_cfg[name]:
            if group in lookup:
                raise ValueError(f"group {group} listed in both {lookup[group]} and {name}")
            lookup[group] = name
    missing = set(catalog["group"]) - set(lookup)
    if missing:
        raise ValueError(f"groups without a split: {sorted(missing)}")
    out = catalog.copy()
    out["split"] = out["group"].map(lookup)
    return out


def check_no_overlap(catalog: pd.DataFrame) -> None:
    """Raise if any group or recording appears in more than one split."""
    for key in ("group", "pair_id"):
        n = catalog.groupby(key)["split"].nunique()
        bad = n[n > 1]
        if len(bad):
            raise AssertionError(f"{key} values in several splits: {list(bad.index)}")
