"""Train (or retrain) the shared population model from everyone's data and save it.

Usage:
  python -m scripts.train_population                 # from the app database (HALO_DB)
  python -m scripts.train_population --synthetic 300 # from a simulated cohort, to bootstrap before real users

Retrain on a schedule (e.g. weekly). The personal layer refits on the fly at each forecast.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from halo.config import settings
from halo.db import DB
from halo.model.forecaster import build_population_table
from halo.model.population import PopulationModel
from halo.synth import make_cohort


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=0, help="train on N simulated users instead of the database")
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--out", default=str(Path(settings.model_dir) / "population.pkl"))
    a = ap.parse_args()
    if a.synthetic:
        db = DB(":memory:")
        uids = make_cohort(db, n_users=a.synthetic, n_days=a.days)
    else:
        db = DB(settings.db_path)
        uids = [u for u in db.list_users() if len(db.days(u)) >= 14]
    if not uids:
        raise SystemExit("no users with 14+ logged days yet")
    df = build_population_table(db, uids)
    model = PopulationModel().fit(df, policy=settings.missing_policy)
    model.save(a.out)
    print(f"trained on {len(uids)} users, {int((~df['y'].isna()).sum()):,} labelled days -> {a.out}")


if __name__ == "__main__":
    main()
