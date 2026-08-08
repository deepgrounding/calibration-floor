"""Leave-one-out floor prediction across cells (content margin), 2026-07-20.

For every gate-passing, sealed cell (paraphrase arm excluded — no seal):
  dev half    -> acc0, ALWAYS r/d, best-signal AUROC   (all on bothok rows)
  holdout half-> empirical max_tau Delta(tau) for that signal (bothok rows)

then cf_core.loo_floor_predict compares the floor criterion's point
prediction of max Delta against majority / acc0-only baselines under LOO,
plus a binary floor-pass confusion table (predicted AUROC>AUROC* vs actual
max Delta >= delta).

Holdout rows are decrypted via the stored per-cell Fernet key. The one-shot
decrypt ceremony (evaluate_holdout.py) already ran for every cell at queue
time; this reuse is a labeled cross-cell exploratory analysis, not a second
tau selection.

Usage:
  uv run --with numpy --with scipy --with cryptography python loo_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_core import (  # noqa: E402
    PLACEHOLDER_STRINGS,
    auroc,
    flip_components,
    loo_floor_predict,
    solve_delta_floor_auroc_star,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HOLDOUT_DIR = DATA_DIR / "holdout"
DELTA = 0.01
SIGNALS = ("p_norm", "p_true", "conf_verb", "a_softmax", "seq_ll")


def is_bad(ans) -> bool:
    return ans is None or (
        isinstance(ans, str) and any(p in ans for p in PLACEHOLDER_STRINGS)
    )


def bothok(rows: list[dict]) -> list[dict]:
    return [r for r in rows if not is_bad(r.get("a0_answer")) and not is_bad(r.get("yf_answer"))]


def load_dev(name: str) -> list[dict] | None:
    p = HOLDOUT_DIR / f"{name}.dev.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in p.open() if l.strip()]


def load_holdout(name: str) -> list[dict] | None:
    sealed = HOLDOUT_DIR / f"{name}.holdout.sealed"
    keyp = HOLDOUT_DIR / f"{name}.holdout.key"
    if not (sealed.exists() and keyp.exists()):
        return None
    from cryptography.fernet import Fernet

    return json.loads(Fernet(keyp.read_bytes()).decrypt(sealed.read_bytes()).decode())


def best_signal(rows: list[dict]) -> tuple[str | None, float]:
    y0 = np.array([r["y0"] for r in rows])
    best, best_auc = None, float("nan")
    for sig in SIGNALS:
        v = np.array([r.get(sig, float("nan")) or float("nan") for r in rows], dtype=float)
        m = ~np.isnan(v)
        if m.sum() < 30 or len(set(y0[m])) < 2:
            continue
        a = auroc(-v[m], 1 - y0[m])
        if np.isnan(best_auc) or a > best_auc:
            best, best_auc = sig, a
    return best, float(best_auc)


def max_delta_empirical(rows: list[dict], sig: str) -> float:
    """max over a tau grid of Delta(tau) = helpful - harmful, trigger = conf < tau."""
    sub = [r for r in rows if r.get(sig) is not None and not np.isnan(float(r.get(sig)))]
    if len(sub) < 20:
        return float("nan")
    y0 = np.array([r["y0"] for r in sub])
    yf = np.array([r["yf"] for r in sub])
    conf = np.array([float(r[sig]) for r in sub])
    n = len(sub)
    best = 0.0  # tau below min(conf): nothing triggers, Delta = 0
    for tau in np.unique(np.quantile(conf, np.linspace(0.05, 1.0, 20))):
        trig = conf < tau
        delta = ((trig & (y0 == 0) & (yf == 1)).sum() - (trig & (y0 == 1) & (yf == 0)).sum()) / n
        best = max(best, float(delta))
    # ALWAYS endpoint (trigger everything) included explicitly
    delta_all = ((y0 == 0) & (yf == 1)).mean() - ((y0 == 1) & (yf == 0)).mean()
    return max(best, float(delta_all))


def main() -> None:
    cells, diag = [], {}
    for meta_path in sorted(HOLDOUT_DIR.glob("*.seal_meta.json")):
        meta = json.loads(meta_path.read_text())
        name = meta["name"]
        # The four retrospective W1 seals predate the naming convention (no
        # qwen35_/gemma prefix) and are pre-fix, non-blind data -- excluded.
        if meta.get("retrospective") or not (name.startswith("qwen35_") or name.startswith("gemma")):
            continue
        dev, hold = load_dev(name), load_holdout(name)
        if dev is None or hold is None:
            continue
        dev_c, hold_c = bothok(dev), bothok(hold)
        if len(dev_c) < 40 or len(hold_c) < 40:
            print(f"[skip] {name}: content-margin n too small (dev {len(dev_c)}, holdout {len(hold_c)})")
            continue
        y0 = np.array([r["y0"] for r in dev_c])
        yf = np.array([r["yf"] for r in dev_c])
        fc = flip_components(y0, yf, np.ones(len(y0), dtype=bool))
        sig, auc = best_signal(dev_c)
        if sig is None:
            print(f"[skip] {name}: no usable signal on dev content margin")
            continue
        md_actual = max_delta_empirical(hold_c, sig)
        if np.isnan(md_actual):
            print(f"[skip] {name}: holdout max-Delta not computable for {sig}")
            continue
        star = solve_delta_floor_auroc_star(fc["acc0"], fc["r"], fc["d"], delta=DELTA)
        cells.append({
            "name": name, "auroc": auc, "acc0": fc["acc0"], "r": fc["r"], "d": fc["d"],
            "delta": DELTA, "max_delta_actual": md_actual,
        })
        diag[name] = {
            "n_dev_content": len(dev_c), "n_holdout_content": len(hold_c),
            "best_signal": sig, "auroc_dev": auc,
            "auroc_star": float(star), "lambda": float(fc["acc0"] * fc["d"] / max((1 - fc["acc0"]) * fc["r"], 1e-9)),
            "pred_floor_pass": bool(not np.isnan(star) and auc > star),
            "actual_floor_pass": bool(md_actual >= DELTA),
            "max_delta_holdout": md_actual,
        }

    res = loo_floor_predict(cells)
    tp = sum(1 for d in diag.values() if d["pred_floor_pass"] and d["actual_floor_pass"])
    tn = sum(1 for d in diag.values() if not d["pred_floor_pass"] and not d["actual_floor_pass"])
    fp = sum(1 for d in diag.values() if d["pred_floor_pass"] and not d["actual_floor_pass"])
    fn = sum(1 for d in diag.values() if not d["pred_floor_pass"] and d["actual_floor_pass"])
    n = len(diag)
    maj = max(tp + fn, tn + fp)  # majority-class count

    print(f"\n=== LOO floor prediction (content margin, {n} sealed cells) ===")
    print(f"{'cell':<28} {'sig':>9} {'AUROC':>6} {'AUROC*':>7} {'pred':>5} {'maxD_hold':>9} {'actual':>6}")
    for name, d in sorted(diag.items()):
        star_s = f"{d['auroc_star']:.3f}" if not np.isnan(d["auroc_star"]) else "  n/a"
        print(f"{name:<28} {d['best_signal']:>9} {d['auroc_dev']:>6.3f} {star_s:>7} "
              f"{'pass' if d['pred_floor_pass'] else 'fail':>5} {d['max_delta_holdout']:>+9.3f} "
              f"{'pass' if d['actual_floor_pass'] else 'fail':>6}")
    print(f"\nbinary floor-pass confusion: TP={tp} TN={tn} FP={fp} FN={fn} "
          f"-> accuracy {(tp+tn)/n:.2f} vs majority baseline {maj/n:.2f}")
    print(f"LOO MAE of max Delta: floor {res['floor_mae']:.4f} | majority {res['majority_mae']:.4f} "
          f"| acc0-only {res['acc0_only_mae']:.4f}")
    print(f"floor beats majority: {res['floor_beats_majority']} | beats acc0-only: {res['floor_beats_acc0_only']}")

    out = {"delta": DELTA, "cells": diag, "loo": res,
           "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
                         "accuracy": (tp + tn) / n if n else float("nan"),
                         "majority_baseline": maj / n if n else float("nan")}}
    (DATA_DIR / "loo_floor_prediction.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {DATA_DIR / 'loo_floor_prediction.json'}")


if __name__ == "__main__":
    main()
