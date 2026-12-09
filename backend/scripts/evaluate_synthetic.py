"""End-to-end check on a simulated cohort.

1. Simulate users (hidden triggers, missing logs on attack days, noisy onboarding answers).
2. Train the population model on 80% of users.
3. For the held-out 20%, replay time: every 14 days refit the personal model on the past and
   forecast the next 14 days. Compare model variants by phase of use (cold start -> months in).
4. Check whether the case-crossover trigger finder recovers each person's hidden triggers.

Usage: python -m scripts.evaluate_synthetic [--users 300] [--days 180]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from halo.db import DB
from halo.features import build_frame, personal_matrix
from halo.model.personal import PersonalModel
from halo.model.population import PopulationModel, expand_soft_labels
from halo.model.priors import onboarding_prior
from halo.model.triggers import find_triggers
from halo.synth import make_cohort

TRUTH_TO_FEATURE = {"short_sleep": "short_sleep", "letdown": "letdown", "long_fast": "long_fast",
                    "alcohol": "alcohol2", "pressure_drop": "pressure_drop", "ac_cold": "ac_cold",
                    "caffeine_withdrawal": "caf_withdrawal", "aged_food": "aged_food", "menstrual": "peri_tomorrow"}
PHASES = [(14, 42, "days 14-42 (cold start)"), (42, 98, "days 42-98"), (98, 999, "days 98+")]


def main(n_users: int, n_days: int, seed: int) -> dict:
    t0 = time.time()
    db = DB(":memory:")
    end = date(2026, 12, 1)
    uids = make_cohort(db, n_users=n_users, n_days=n_days, seed=seed, end=end)
    rng = np.random.default_rng(seed)
    rng.shuffle(uids)
    n_train = int(len(uids) * 0.8)
    train, test = uids[:n_train], uids[n_train:]
    frames = {u: build_frame(db, u, end=end) for u in uids}
    print(f"simulated {n_users} users x {n_days} days in {time.time() - t0:.0f}s")

    tr = pd.concat([frames[u] for u in train])
    pop = PopulationModel().fit(tr, policy="soft")
    known = tr[~tr["y"].isna()]
    base_lr = LogisticRegression().fit(known[["attacks_30d"]], known["y"])
    print(f"population model trained on {len(known):,} labelled days, base rate {pop.base_rate:.3f}")

    variants = {
        "A recent-frequency baseline": None,
        "B population GBM": None,
        "C pop + personal, onboarding prior (decaying)": dict(prior=True, half=30.0, pop=True),
        "D pop + personal, no onboarding prior": dict(prior=False, half=30.0, pop=True),
        "E pop + personal, onboarding prior never fades": dict(prior=True, half=1e9, pop=True),
        "F personal only (no population model)": dict(prior=True, half=30.0, pop=False),
    }
    preds: dict[str, list] = {k: [] for k in variants}
    ys, phase_of = [], []
    start = pd.Timestamp(end - timedelta(days=n_days - 1))
    for u in test:
        f = frames[u]
        prof = db.get_user(u)["profile"]
        pri = onboarding_prior(prof)
        off_all = pop.predict_logit(f)
        for t in range(14, n_days - 1, 14):
            cut = start + pd.Timedelta(days=t)
            past = f[f.index < cut - pd.Timedelta(days=1)]  # label of day d needs d+1 to have passed
            fut = f[(f.index >= cut) & (f.index < cut + pd.Timedelta(days=14))]
            fut = fut[~fut["y"].isna()]
            if not len(fut):
                continue
            off_f = off_all[f.index.get_indexer(fut.index)]
            rows, y, w = expand_soft_labels(past, "soft")
            age = (rows.index.max() - rows.index).days.to_numpy().astype(float) if len(rows) else None
            for name, cfg in variants.items():
                if name.startswith("A"):
                    p = base_lr.predict_proba(fut[["attacks_30d"]])[:, 1]
                elif name.startswith("B"):
                    p = 1 / (1 + np.exp(-off_f))
                else:
                    mu = pri["mu"] if cfg["prior"] else {}
                    m = PersonalModel(mu=mu, base_logit=pri["base_logit"] if cfg["prior"] else np.log(pop.base_rate / (1 - pop.base_rate)),
                                      half_days=cfg["half"])
                    off_r = pop.predict_logit(rows) if (cfg["pop"] and len(rows)) else None
                    m.fit(personal_matrix(rows), y, off_r, age_days=age, sample_weight=w)
                    p = m.predict_proba(personal_matrix(fut), off_f if cfg["pop"] else None)
                preds[name].extend(p.tolist())
            ys.extend(fut["y"].tolist())
            phase_of.extend([t] * len(fut))
    ys_a, ph = np.array(ys), np.array(phase_of)
    results = {}
    print("\nForecast quality on held-out users (AUC higher is better, Brier lower is better)")
    header = f"{'model':50s}" + "".join(f"{lab:>26s}" for _, _, lab in PHASES) + f"{'all':>14s}"
    print(header)
    for name in variants:
        p = np.array(preds[name])
        cells, res = [], {}
        for lo, hi, lab in PHASES:
            m = (ph >= lo) & (ph < hi)
            auc, br = roc_auc_score(ys_a[m], p[m]), brier_score_loss(ys_a[m], p[m])
            res[lab] = {"auc": round(auc, 3), "brier": round(br, 4)}
            cells.append(f"AUC {auc:.3f} B {br:.3f}")
        auc_all = roc_auc_score(ys_a, p)
        res["all"] = {"auc": round(auc_all, 3), "brier": round(brier_score_loss(ys_a, p), 4)}
        results[name] = res
        print(f"{name:50s}" + "".join(f"{c:>26s}" for c in cells) + f"{auc_all:>14.3f}")
    print(f"evaluated {len(ys_a):,} forecasts, attack rate {ys_a.mean():.3f}")

    # ---- trigger recovery ----
    tp = fp = fn = 0
    sr_tp = sr_fp = 0
    choc_flagged = choc_reclassified = 0
    for u in test:
        truth = db.get_user(u)["profile"]["_truth"]["sens"]
        fr = frames[u]
        # a hidden trigger only counts if the person actually ran into it on 8+ logged days
        true_set = {TRUTH_TO_FEATURE[k] for k, v in truth.items()
                    if k in TRUTH_TO_FEATURE and v > 0.3
                    and fr.loc[fr["logged"] == 1, TRUTH_TO_FEATURE[k]].fillna(0).sum() >= 8}
        out = find_triggers(fr)
        found = {r["factor"] for r in out["factors"] if r["verdict"] in ("strong suspect", "likely")}
        for r in out["factors"]:
            if r["factor"] == "chocolate":
                if r["verdict"] in ("strong suspect", "likely"):
                    choc_flagged += 1
                else:
                    choc_reclassified += 1
        tp += len(found & true_set); fp += len(found - true_set); fn += len(true_set - found)
        pri = onboarding_prior(db.get_user(u)["profile"])["mu"]
        rep = {k for k, v in pri.items() if v > 0 and k != "high_stress"}
        sr_tp += len(rep & true_set); sr_fp += len(rep - true_set)
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    print("\nPersonal trigger finder after", n_days, "days (held-out users)")
    print(f"  precision {prec:.2f}  recall {rec:.2f}  (true flagged {tp}, false flagged {fp}, missed {fn})")
    print(f"  self-reported triggers at onboarding: precision {sr_tp / max(sr_tp + sr_fp, 1):.2f}")
    print(f"  chocolate (never a true trigger here): flagged as cause for {choc_flagged} users, "
          f"correctly not flagged for {choc_reclassified}")
    results["triggers"] = {"precision": round(prec, 3), "recall": round(rec, 3),
                           "self_report_precision": round(sr_tp / max(sr_tp + sr_fp, 1), 3),
                           "chocolate_flagged": choc_flagged, "chocolate_as_craving": choc_reclassified}
    print(f"\ndone in {time.time() - t0:.0f}s")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=300)
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = main(a.users, a.days, a.seed)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
