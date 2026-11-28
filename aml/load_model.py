"""load_model.py - load the registered model by name and version only, and prove it is the evaluated model.

    python3 aml/load_model.py                       # dubai-rent-model version 1
    python3 aml/load_model.py --version 1

Adapted from Lab-9 project/load_model.py (the CLI route: az ml model show + download, then MLflow loads it).
Added for this project:
  1. Re-predicts the 200 fixed check rows the final job saved (docs/evidence/phase2/final/check_rows.json)
     and compares with the predictions that job made. Equal answers mean the registered files are the
     model that was evaluated on the holdout.
  2. Scores one raw record through aml/dubai_features.py, the same path the endpoint will use.
Writes docs/evidence/phase2/registry/load_check.json.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AML = Path(__file__).resolve().parent
REPO = AML.parent
sys.path.insert(0, str(AML))
from dubai_features import (frequent_sub_types, known_areas, model_features, prepare,  # noqa: E402
                            raw_to_features)

TOLERANCE = 1e-6   # relative; the same files on the same library versions should agree to rounding
EXAMPLE = {"area_name_en": "Jumeirah Village Circle", "property_type": "Flat",
           "property_sub_type": "1 bed rooms+hall", "size_m2": 75.0, "reg_type": "New",
           "contract_start_date": "2023-06-01"}


def az(*args):
    cmd = ["az", "ml", *args]
    for flag, env in (("-g", "RG"), ("-w", "WS")):
        if os.environ.get(env):
            cmd += [flag, os.environ[env]]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if out.returncode != 0:
        raise SystemExit(f"{' '.join(cmd[:5])} failed: {out.stderr.strip()[-400:]}")
    return out.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dubai-rent-model")
    ap.add_argument("--version", default="1")
    a = ap.parse_args()
    import mlflow.sklearn

    info = json.loads(az("model", "show", "-n", a.name, "-v", a.version, "-o", "json"))
    tags = info.get("tags") or {}
    dl = REPO / "runs" / f"{a.name}-v{a.version}"
    if not list(dl.rglob("MLmodel")):
        az("model", "download", "-n", a.name, "-v", a.version, "--download-path", str(dl))
    mlmodel = next(dl.rglob("MLmodel"), None)
    if mlmodel is None:
        raise SystemExit(f"downloaded {dl} but found no MLmodel file in it")
    model = mlflow.sklearn.load_model(str(mlmodel.parent))
    feats = model_features(model)
    print(f"model   : {a.name}:{a.version} (loaded by name and version)")
    print(f"from    : job {tags.get('training_job', '?')}, commit {tags.get('git_commit', '?')[:7]}, "
          f"data {tags.get('data_asset', '?')} ({tags.get('data_sha256', '?')[:12]}...)")
    print(f"expects : {feats}")
    print(f"knows   : {len(known_areas(model))} areas, {len(frequent_sub_types(model))} sub-type labels (+ 'other')")

    # 1. The 200 fixed check rows: registered model vs the final job's own predictions.
    rows = pd.DataFrame(json.loads((REPO / "docs/evidence/phase2/final/check_rows.json").read_text()))
    pred = model.predict(prepare(rows, feats))
    rel = np.abs(pred - rows["model_rent"].to_numpy(float)) / rows["model_rent"].to_numpy(float)
    same = bool(rel.max() <= TOLERANCE)
    print(f"check   : {len(rows)} fixed holdout rows, largest relative difference {rel.max():.2e} "
          f"(tolerance {TOLERANCE:g}) -> {'SAME as the evaluated model' if same else 'DIFFERENT'}")

    # 2. One raw record through the endpoint's feature rules.
    raw = pd.DataFrame([EXAMPLE])
    X = prepare(raw_to_features(raw, frequent_sub_types(model)), feats)
    rent = float(model.predict(X)[0])
    print(f"example : {EXAMPLE}")
    print(f"          -> features {X.iloc[0].to_dict()}")
    print(f"          -> predicted monthly rent {rent:,.0f} AED")

    out = REPO / "docs/evidence/phase2/registry"
    out.mkdir(parents=True, exist_ok=True)
    (out / "load_check.json").write_text(json.dumps({
        "model": f"{a.name}:{a.version}", "loaded_via": "az ml model download + mlflow.sklearn.load_model",
        "tags": tags, "features": feats, "check_rows": len(rows), "max_relative_difference": float(rel.max()),
        "tolerance": TOLERANCE, "same_as_evaluated": same,
        "example_raw": EXAMPLE, "example_features": {k: (None if pd.isna(v) else v) for k, v in X.iloc[0].to_dict().items()},
        "example_prediction_aed": rent}, indent=2, default=str) + "\n")
    print("wrote docs/evidence/phase2/registry/load_check.json")
    if not same:
        raise SystemExit("STOP: the registered model does not reproduce the evaluated predictions")


if __name__ == "__main__":
    main()
