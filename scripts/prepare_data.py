"""Week 2: catalog the hydrophone recordings, assign splits and write a data card.

Outputs data/processed/catalog.csv (one row per H1/H2 pair) and
data/processed/data_card.md. Windows are produced on demand by
leakloc.data.dataset.real_windows, so nothing large is cached.
"""
from __future__ import annotations

import argparse

from leakloc.config import load_config, resolve
from leakloc.data.dataset import LEAK_TYPES, background_noise_paths, build_catalog, load_raw, pair_windows
from leakloc.data.split import assign_split, check_no_overlap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = resolve(cfg["real"]["root"])
    sig = cfg["signal"]

    cat = assign_split(build_catalog(root), cfg["split"])
    check_no_overlap(cat)
    cat["n_windows"] = [
        len(pair_windows(r, sig["fs"], sig["window"], sig["hop"])) for _, r in cat.iterrows()
    ]
    out = resolve("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    cat.to_csv(out / "catalog.csv", index=False)

    usable = cat[cat.sync_ok]
    lines = [
        "# Data card: hydrophone recordings",
        "",
        "Source: Aghashahi, Sela & Banks (2023), *Benchmarking dataset for leak detection and",
        "localization in water distribution systems*, Data in Brief 48:109148;",
        "Mendeley Data DOI 10.17632/tbrnp6vrnj.1 (file `Hydrophone.zip`, SHA-256",
        "`d070b62306e1146072bc6929c64203af95e2a1df21a52ce6d93fe1a75395a38d`).",
        "",
        "| Field | Value |",
        "|---|---|",
        "| Testbed | 47 m of 152.4 mm schedule-80 PVC, looped (LO) or branched (BR) |",
        "| Sensors | 2 hydrophones (H1, H2) at two hydrants, symmetric about the leak |",
        "| Format | headerless little-endian int32 PCM, 8 kHz, mono per file |",
        f"| Pairs | {len(cat)} ({int(cat.is_leak.sum())} leak, {int((~cat.is_leak).sum())} no-leak) |",
        f"| Duration per pair | {cat.duration_s.min():.1f}-{cat.duration_s.max():.1f} s |",
        f"| Pairs with unequal H1/H2 length (excluded) | {', '.join(cat.loc[~cat.sync_ok, 'pair_id']) or 'none'} |",
        f"| Background-noise recordings | {len(background_noise_paths(root))} (saw and traffic, no flow) |",
        f"| Window / hop | {sig['window']} / {sig['hop']} samples |",
        "",
        "Leak types: " + ", ".join(f"{k} = {v}" for k, v in LEAK_TYPES.items()) + ".",
        "Demand: 0.18 / 0.47 L/s, ND = none, Transient = 0.47 L/s cut to 0 at ~20 s.",
        "Background: N = construction/traffic noise played, NN = none.",
        "",
        "## Labels and their limits",
        "",
        "The dataset gives no sensor-to-leak distances. The paper states the hydrophones are",
        "symmetric about the leak, so the ground-truth TDOA is taken as 0 and the true leak",
        "position as the midpoint. Every leak recording therefore has the same label; the",
        "real data can test whether an estimator finds the zero-lag arrival, but cannot test",
        "localization at other positions. That is the reason for the simulator (Week 3).",
        "",
        "## Split (by topology x leak-type group, never by window)",
        "",
        "| Split | Groups | Pairs | Leak pairs | Windows |",
        "|---|---|---|---|---|",
    ]
    for name in ("train", "val", "test"):
        s = usable[usable.split == name]
        lines.append(
            f"| {name} | {', '.join(cfg['split'][name])} | {len(s)} | {int(s.is_leak.sum())} | {int(s.n_windows.sum())} |"
        )
    noise_len = [len(load_raw(p)) / 8000 for p in background_noise_paths(root)]
    lines += ["", f"Background-noise lengths: {', '.join(f'{d:.1f} s' for d in noise_len)}."]
    (out / "data_card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(cat.groupby("split")[["is_leak", "n_windows"]].sum())
    print(f"wrote {out / 'catalog.csv'} and data_card.md")


if __name__ == "__main__":
    main()
