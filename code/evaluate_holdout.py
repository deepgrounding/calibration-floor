"""Sealed dev/holdout evaluation per ANALYSIS_PLAN_OPT3.md "Holdout isolation protocol":

  1. Generate always-revise trajectories for all samples.
  2. Immediately after scoring, split by seed 2026 into dev/holdout.
  3. Encrypt holdout y and Delta-related fields (Fernet; key held separately,
     not opened until tau* is frozen).
  4. Select tau* on DEV ONLY (maximize Delta_dev per (cell, signal)).
  5. Decrypt holdout; evaluate once; no re-tuning.

Three subcommands mirror the three protocol phases and refuse to be replayed
out of order or silently re-run once a phase has committed:

  python evaluate_holdout.py seal        --traj <full.jsonl> --name <cell> --out-dir <dir>
  python evaluate_holdout.py select-tau  --name <cell> --dir <dir> --signal p_norm
  python evaluate_holdout.py decrypt-eval --name <cell> --dir <dir>

The "encryption" here is a procedural safeguard against the analyst's own
temptation to peek/re-tune, not a security control against an adversary with
filesystem access (key and ciphertext live side by side). What it buys is a
two-phase discipline: tau* selection literally cannot see holdout plaintext
because the file split keeps it out of process until step 3 runs.

IMPORTANT: for the four W1 screen cells generated before this script existed,
full-sample AUROC/floor_pass/best_tau were already computed and reported in
main.md and logs BEFORE any split existed. Running this pipeline on those
files is a *retrospective* methodological check only -- true blinding is void
for them. --retrospective must be passed to `seal` for those cells, and the
final report is labeled accordingly. Only cells sealed *before* any full-
sample stats are computed qualify as primary H1/H2 evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cf_core import (  # noqa: E402
    best_tau,
    cv_r_d_over_tau,
    delta_identity,
    flip_components,
    gate_accuracy,
    lambda_floor,
    oracle_regret,
    random_gate_baseline,
    triggered_mask,
)


def load_traj(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def split_ids(task_ids: list[str], seed: int = 2026) -> tuple[set[str], set[str]]:
    """Deterministic 50/50 split keyed by task_id + seed (independent of file
    row order, so it is stable across --resume re-generations or reruns)."""

    def h(tid: str) -> int:
        return int(hashlib.sha256(f"{seed}:{tid}".encode()).hexdigest(), 16)

    order = sorted(task_ids, key=h)
    n_dev = len(order) // 2
    return set(order[:n_dev]), set(order[n_dev:])


def cmd_seal(args: argparse.Namespace) -> None:
    out_dir = args.dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sealed_path = out_dir / f"{args.name}.holdout.sealed"
    key_path = out_dir / f"{args.name}.holdout.key"
    dev_path = out_dir / f"{args.name}.dev.jsonl"
    meta_path = out_dir / f"{args.name}.seal_meta.json"

    if sealed_path.exists() and not args.force:
        raise SystemExit(
            f"{sealed_path} already exists. A cell is sealed once; use --force only if you "
            "are certain no full-sample stats were computed from this exact seal before."
        )

    rows = load_traj(args.traj)
    task_ids = [r["task_id"] for r in rows]
    dev_ids, holdout_ids = split_ids(task_ids, seed=args.seed)

    dev_rows = [r for r in rows if r["task_id"] in dev_ids]
    holdout_rows = [r for r in rows if r["task_id"] in holdout_ids]

    from cryptography.fernet import Fernet

    key = Fernet.generate_key()
    fernet = Fernet(key)
    payload = json.dumps(holdout_rows).encode()
    token = fernet.encrypt(payload)

    sealed_path.write_bytes(token)
    key_path.write_bytes(key)
    with dev_path.open("w") as f:
        for r in dev_rows:
            f.write(json.dumps(r) + "\n")

    meta = {
        "name": args.name,
        "source_traj": str(args.traj),
        "seed": args.seed,
        "n_total": len(rows),
        "n_dev": len(dev_rows),
        "n_holdout": len(holdout_rows),
        "sealed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "retrospective": bool(args.retrospective),
        "retrospective_note": (
            "Full-sample stats for this trajectory were already computed and "
            "reported before this seal existed (W1 gate screen). NOT eligible "
            "as primary H1/H2 evidence; retrospective/methodological only."
            if args.retrospective
            else None
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Sealed. dev={len(dev_rows)} holdout={len(holdout_rows)} -> {out_dir}/{args.name}.*")
    if args.retrospective:
        print("NOTE: sealed with --retrospective (blinding void; see seal_meta.json).")


def cmd_select_tau(args: argparse.Namespace) -> None:
    dev_path = args.dir / f"{args.name}.dev.jsonl"
    tau_path = args.dir / f"{args.name}.tau_frozen.json"
    if not dev_path.exists():
        raise SystemExit(f"{dev_path} missing -- run `seal` first.")
    if tau_path.exists() and not args.force:
        raise SystemExit(f"{tau_path} already frozen. Use --force to knowingly re-tune (breaks the protocol).")

    rows = load_traj(dev_path)
    y0 = np.array([r["y0"] for r in rows])
    yf = np.array([r["yf"] for r in rows])
    conf = np.array([r.get(args.signal, float("nan")) for r in rows], dtype=float)
    if np.any(np.isnan(conf)):
        med = float(np.nanmedian(conf))
        conf = np.where(np.isnan(conf), med, conf)

    cv = cv_r_d_over_tau(y0, yf, conf)
    tau_star, delta_dev = best_tau(y0, yf, conf)
    acc_never, acc_always = float(y0.mean()), float(yf.mean())
    acc_sel_dev = gate_accuracy(y0, yf, conf, tau_star)

    record = {
        "name": args.name,
        "signal": args.signal,
        "delta_target": args.delta,
        "n_dev": len(rows),
        "tau_star": tau_star,
        "delta_dev": delta_dev,
        "acc_never_dev": acc_never,
        "acc_always_dev": acc_always,
        "acc_select_dev": acc_sel_dev,
        "cv_r": cv["cv_r"],
        "cv_d": cv["cv_d"],
        "use_constant_rd_floor": cv["use_constant_rd_floor"],
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tau_path.write_text(json.dumps(record, indent=2))
    print(f"tau* frozen on DEV ONLY (n={len(rows)}): tau*={tau_star:.4f} Delta_dev={delta_dev:.4f}")
    print(f"  CV(r)={cv['cv_r']:.3f} CV(d)={cv['cv_d']:.3f} "
          f"constant_rd_floor_valid={cv['use_constant_rd_floor']} "
          f"(if False, per prereg use fully tau-resolved identity, not median-tau r/d)")
    print(f"Wrote {tau_path}")


def cmd_decrypt_eval(args: argparse.Namespace) -> None:
    sealed_path = args.dir / f"{args.name}.holdout.sealed"
    key_path = args.dir / f"{args.name}.holdout.key"
    tau_path = args.dir / f"{args.name}.tau_frozen.json"
    meta_path = args.dir / f"{args.name}.seal_meta.json"
    report_path = args.dir / f"{args.name}.holdout_report.json"

    for p in (sealed_path, key_path, tau_path, meta_path):
        if not p.exists():
            raise SystemExit(f"{p} missing -- run `seal` then `select-tau` first.")
    if report_path.exists() and not args.force:
        raise SystemExit(
            f"{report_path} already exists -- holdout is evaluated EXACTLY ONCE per protocol. "
            "Use --force only if you are knowingly redoing a broken run."
        )

    tau_rec = json.loads(tau_path.read_text())
    meta = json.loads(meta_path.read_text())

    from cryptography.fernet import Fernet

    key = key_path.read_bytes()
    token = sealed_path.read_bytes()
    holdout_rows = json.loads(Fernet(key).decrypt(token).decode())

    signal = tau_rec["signal"]
    tau_star = tau_rec["tau_star"]
    y0 = np.array([r["y0"] for r in holdout_rows])
    yf = np.array([r["yf"] for r in holdout_rows])
    conf = np.array([r.get(signal, float("nan")) for r in holdout_rows], dtype=float)
    if np.any(np.isnan(conf)):
        med = float(np.nanmedian(conf))
        conf = np.where(np.isnan(conf), med, conf)

    comp = flip_components(y0, yf, triggered_mask(conf, tau_star))
    identity_err = abs(
        comp["Delta"] - delta_identity(comp["acc0"], comp["TPR"], comp["FPR"], comp["r"], comp["d"])
    )
    acc_never, acc_always = float(y0.mean()), float(yf.mean())
    acc_sel = gate_accuracy(y0, yf, conf, tau_star)
    gain = acc_sel - max(acc_never, acc_always)
    regret = oracle_regret(y0, yf, conf, tau_star)
    trig_rate = float(triggered_mask(conf, tau_star).mean())
    baseline = random_gate_baseline(y0, yf, trig_rate)
    lam = lambda_floor(comp["acc0"], max(comp["r"], 1e-6), max(comp["d"], 1e-6))

    report = {
        "name": args.name,
        "retrospective": meta.get("retrospective", False),
        "n_holdout": len(holdout_rows),
        "signal": signal,
        "tau_star_from_dev": tau_star,
        "delta_dev": tau_rec["delta_dev"],
        "acc_never_holdout": acc_never,
        "acc_always_holdout": acc_always,
        "acc_select_holdout": acc_sel,
        "gain_holdout": gain,
        "Delta_holdout": comp["Delta"],
        "lambda_holdout": lam,
        "identity_err": identity_err,
        "oracle_regret": regret,
        "random_gate_baseline": baseline,
        "decrypted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report_path.write_text(json.dumps(report, indent=2))

    label = "RETROSPECTIVE (blinding void)" if report["retrospective"] else "SEALED/BLIND (primary-eligible)"
    print(f"=== Holdout decrypted ONCE [{label}] ===")
    print(f"n_holdout={len(holdout_rows)} signal={signal} tau*(dev)={tau_star:.4f}")
    print(f"acc_never={acc_never:.4f} acc_always={acc_always:.4f} acc_select={acc_sel:.4f} "
          f"gain={gain:.4f}")
    print(f"Delta_holdout={comp['Delta']:.4f} lambda={lam:.3f} identity_err={identity_err:.2e}")
    print(f"oracle_regret_frac={regret['regret_frac']:.3f} pass_h2_target={regret['pass_h2_target']}")
    print(f"random_gate_baseline(matched rate={trig_rate:.3f}): mean_acc={baseline['mean_acc']:.4f} "
          f"p95={baseline['p95_acc']:.4f}  selective_beats_random={acc_sel > baseline['p95_acc']}")
    print(f"Wrote {report_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_seal = sub.add_parser("seal")
    p_seal.add_argument("--traj", type=Path, required=True)
    p_seal.add_argument("--name", required=True)
    p_seal.add_argument("--dir", type=Path, required=True)
    p_seal.add_argument("--seed", type=int, default=2026)
    p_seal.add_argument("--retrospective", action="store_true",
                         help="Mark this cell as post-hoc sealed (full-sample stats already seen).")
    p_seal.add_argument("--force", action="store_true")
    p_seal.set_defaults(func=cmd_seal)

    p_tau = sub.add_parser("select-tau")
    p_tau.add_argument("--name", required=True)
    p_tau.add_argument("--dir", type=Path, required=True)
    p_tau.add_argument("--signal", default="p_norm", choices=["p_norm", "seq_ll", "conf_verb", "mean_logprob"])
    p_tau.add_argument("--delta", type=float, default=0.01)
    p_tau.add_argument("--force", action="store_true")
    p_tau.set_defaults(func=cmd_select_tau)

    p_dec = sub.add_parser("decrypt-eval")
    p_dec.add_argument("--name", required=True)
    p_dec.add_argument("--dir", type=Path, required=True)
    p_dec.add_argument("--force", action="store_true")
    p_dec.set_defaults(func=cmd_decrypt_eval)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
