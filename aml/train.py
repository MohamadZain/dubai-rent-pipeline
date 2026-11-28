"""train.py - fair monthly rent for Dubai Ejari contracts (DSAI3202 Phase 2, Stages 1-3).

Adapted from Lab-8/Lab-9 project/train.py (data folder from --data, snapshot fingerprint before
training, one scikit-learn Pipeline, MLflow params/metrics/model, single-row latency timing).
Changed for this project: a regression target (monthly rent in AED, trained on its log), MAPE and
MAE instead of accuracy, categorical inputs encoded inside the pipeline, the Phase-0 area-median
baseline scored on the same rows, and a time-based split taken from the immutable snapshot.

Two modes, two jobs:

  --mode validate   (aml/job-validate.yml)  model choices on VALIDATION data only
      train      = split 'train' rows with contract_year 2010-2020 (plausible rows)
      validation = split 'train' rows with contract_year 2021
      Tries every setting in SETTINGS with the main features, picks the lowest validation MAPE,
      then answers the secondary question with that setting (no_timing, with_month).
      The 2022-2023 test rows are not read into a frame that any model sees.

  --mode final      (aml/job-final.yml)     the chosen setting, once, on the untouched holdout
      train = split 'train' (2010-2021, plausible rows); test = split 'test' (2022-2023)
      Scores the model and the Phase-1 baseline lookup v1 on the same test rows, writes the
      verdict, error slices, representative errors and fixed check rows, and logs the model.

Rows flagged plausible_row = false (Phase 1: data-entry errors such as sizes of 930 million m2)
are left out of training. Evaluation reports both views; the verdict uses PRIMARY_ROWS, decided
here before any test result was seen.

Local run on any snapshot folder:
    python train.py --data <snapshot> --mode validate
    python train.py --data <snapshot> --mode final --setting medium --feature_set main
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from dubai_features import CAT_FEATURES, FEATURE_SETS, prepare
from snapshot import snapshot_fingerprint

TARGET = "monthly_rent_aed"     # MAPE and MAE are in AED; the model learns log(TARGET)
TRAIN_LAST_YEAR, VAL_YEAR = 2020, 2021
HYPOTHESIS_MIN_IMPROVEMENT = 0.20
PRIMARY_ROWS = "plausible"      # verdict on test rows that are not flagged data-entry errors; "all" is reported too

# The validation grid: three tree sizes. Early stopping (10% of the training rows, seeded) sets the
# number of boosting rounds inside each setting.
SETTINGS = {
    "small":  dict(learning_rate=0.1, max_iter=500,  max_leaf_nodes=31,  min_samples_leaf=20),
    "medium": dict(learning_rate=0.1, max_iter=800,  max_leaf_nodes=127, min_samples_leaf=50),
    "large":  dict(learning_rate=0.1, max_iter=1000, max_leaf_nodes=255, min_samples_leaf=100, l2_regularization=1.0),
}
READ_COLUMNS = ["contract_id", "split", "area_name_en", "property_type_group", "bedrooms", "sub_type_group",
                "size_m2", "log_size_m2", "reg_type", "contract_year", "contract_month",
                TARGET, "plausible_row"]


def parse_args():
    p = argparse.ArgumentParser(description="Train and evaluate the Dubai rent model.")
    p.add_argument("--data", required=True, help="the mounted snapshot folder (dubai-rents-features)")
    p.add_argument("--mode", choices=["validate", "final"], required=True)
    p.add_argument("--setting", default="", help="final mode: a name from SETTINGS (from the validate job)")
    p.add_argument("--feature_set", default="main", choices=sorted(FEATURE_SETS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--git_commit", default="unknown", help="commit of the submitted code (aml/submit.sh fills it)")
    p.add_argument("--latency_rows", type=int, default=200)
    return p.parse_args()


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def load(folder):
    root = Path(folder)
    parts = sorted((root / "features").glob("*.parquet"))
    if not parts:
        raise SystemExit(f"no parquet under {root / 'features'} - is the data asset path right?")
    df = pd.concat([pd.read_parquet(p, columns=READ_COLUMNS) for p in parts], ignore_index=True)
    base = pd.concat([pd.read_parquet(p) for p in sorted((root / "baseline_area").glob("*.parquet"))],
                     ignore_index=True)
    df["contract_id"] = df["contract_id"].astype(str)
    df["plausible_row"] = df["plausible_row"].astype(bool)
    print(f"loaded {len(df):,} contracts and {len(base)} baseline areas")
    return df, base


def membership(frame):
    """SHA-256 of the sorted contract ids: pins exact split membership."""
    ids = np.sort(frame["contract_id"].to_numpy(dtype=str))
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
def build_model(params, features, seed):
    cats = [f for f in features if f in CAT_FEATURES]
    nums = [f for f in features if f not in CAT_FEATURES]
    prep = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                encoded_missing_value=np.nan, dtype=np.float64), cats),
         ("num", "passthrough", nums)],
        verbose_feature_names_out=False)
    hgb = HistGradientBoostingRegressor(categorical_features=list(range(len(cats))), random_state=seed,
                                        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                        **params)
    # Learn log(rent), predict rent: the encoder, the trees and the back-transform are one object.
    return TransformedTargetRegressor(regressor=Pipeline([("prep", prep), ("model", hgb)]),
                                      func=np.log, inverse_func=np.exp, check_inverse=False)


def baseline_rates(rows):
    """Phase-0 baseline: median monthly rent per m2 by area, plus the overall median as fallback."""
    rpm = rows[TARGET] / rows["size_m2"]
    return rpm.groupby(rows["area_name_en"]).median().to_dict(), float(rpm.median())


def baseline_predict(frame, rates, overall):
    return frame["size_m2"].to_numpy(float) * frame["area_name_en"].map(rates).fillna(overall).to_numpy(float)


def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ape = np.abs(y - p) / y
    return {"mape": float(ape.mean()), "mae": float(np.abs(y - p).mean()),
            "median_ape": float(np.median(ape)), "within_10pct": float((ape <= 0.10).mean()),
            "within_20pct": float((ape <= 0.20).mean()), "median_ratio": float(np.median(p / y)),
            "n": int(len(y))}


def improvement(base_mape, model_mape):
    return (base_mape - model_mape) / base_mape


def time_single_rows(model, X, n):
    """Model-compute latency only (Lab 9). Lab 10's client latency is measured at the endpoint."""
    rows = X.iloc[: min(n, len(X))]
    model.predict(rows.iloc[[0]])
    ms = []
    for i in range(len(rows)):
        t0 = time.perf_counter()
        model.predict(rows.iloc[[i]])
        ms.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(ms)), float(np.percentile(ms, 95))


def fit(params, features, train, seed):
    model = build_model(params, features, seed)
    t0 = time.perf_counter()
    model.fit(prepare(train, features), train[TARGET].to_numpy(float))
    secs = time.perf_counter() - t0
    rounds = int(model.regressor_.named_steps["model"].n_iter_)
    return model, secs, rounds


def native(v):
    """numpy/pandas scalars -> plain JSON values (ints stay ints)."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def write(out, name, obj):
    (out / name).write_text(json.dumps(obj, indent=2, default=str) + "\n")
    mlflow.log_artifact(str(out / name))


def environment():
    return {"python": platform.python_version(),
            "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                         if d.metadata.get("Name")}}


# ----------------------------------------------------------------------------------------------
# Mode 1: validation
# ----------------------------------------------------------------------------------------------
def validate(args, df, data_hash, out):
    train_all = df[df["split"] == "train"]
    train = train_all[(train_all["contract_year"] <= TRAIN_LAST_YEAR) & train_all["plausible_row"]]
    val = train_all[train_all["contract_year"] == VAL_YEAR]
    val_ok = val[val["plausible_row"]]
    del df                                                    # nothing below sees split 'test'
    rates, overall = baseline_rates(train)                    # baseline from the training years only
    base = {"all": scores(val[TARGET], baseline_predict(val, rates, overall)),
            "plausible": scores(val_ok[TARGET], baseline_predict(val_ok, rates, overall))}
    splits = {"mode": "validate", "rule": f"split='train' rows; train contract_year <= {TRAIN_LAST_YEAR} "
              f"and plausible_row; validation contract_year = {VAL_YEAR}",
              "n_train": len(train), "n_val": len(val), "n_val_plausible": len(val_ok),
              "membership_sha256": {"train": membership(train), "val": membership(val)},
              "data_sha256": data_hash}
    mlflow.log_params({"mode": "validate", "seed": args.seed, "data_sha256": data_hash,
                       "git_commit": args.git_commit, "n_train": len(train), "n_val": len(val),
                       "val_year": VAL_YEAR, "train_last_year": TRAIN_LAST_YEAR,
                       "settings": json.dumps(SETTINGS, sort_keys=True), "primary_rows": PRIMARY_ROWS,
                       "train_membership_sha256": splits["membership_sha256"]["train"],
                       "val_membership_sha256": splits["membership_sha256"]["val"]})
    mlflow.log_metrics({"baseline_val_mape": base["plausible"]["mape"],
                        "baseline_val_mape_all_rows": base["all"]["mape"],
                        "baseline_val_mae": base["plausible"]["mae"]})
    print(f"train {len(train):,} rows (<= {TRAIN_LAST_YEAR}), validation {len(val):,} rows ({VAL_YEAR})")
    print(f"baseline   val MAPE {base['plausible']['mape']:.4f}  (all rows {base['all']['mape']:.4f})")

    board = []

    def run(name, setting, feature_set):
        features = FEATURE_SETS[feature_set]
        model, secs, rounds = fit(SETTINGS[setting], features, train, args.seed)
        s_ok = scores(val_ok[TARGET], model.predict(prepare(val_ok, features)))
        s_all = scores(val[TARGET], model.predict(prepare(val, features)))
        fit_sample = train.sample(min(200_000, len(train)), random_state=args.seed)
        s_train = scores(fit_sample[TARGET], model.predict(prepare(fit_sample, features)))
        row = {"name": name, "setting": setting, "feature_set": feature_set, "rounds": rounds,
               "fit_seconds": round(secs, 1), "val_mape": s_ok["mape"], "val_mae": s_ok["mae"],
               "val_median_ape": s_ok["median_ape"], "val_median_ratio": s_ok["median_ratio"],
               "val_mape_all_rows": s_all["mape"], "train_mape": s_train["mape"],
               "val_improvement_vs_baseline": improvement(base["plausible"]["mape"], s_ok["mape"])}
        board.append(row)
        mlflow.log_metrics({f"{name}__{k}": v for k, v in row.items() if isinstance(v, (int, float))})
        print(f"{name:22s} val MAPE {s_ok['mape']:.4f}  MAE {s_ok['mae']:8.1f}  train MAPE {s_train['mape']:.4f}"
              f"  rounds {rounds:4d}  fit {secs:6.1f}s")
        return row

    for setting in SETTINGS:                                   # 1. model choice, main features
        run(f"{setting}-main", setting, "main")
    main_rows = [r for r in board if r["feature_set"] == "main"]
    best = min(main_rows, key=lambda r: r["val_mape"])
    for fs in ("no_timing", "with_month"):                    # 2. secondary question, same setting
        run(f"{best['setting']}-{fs}", best["setting"], fs)

    by_fs = {r["feature_set"]: r for r in board if r["setting"] == best["setting"]}
    chosen = {"setting": best["setting"], "params": SETTINGS[best["setting"]], "feature_set": "main",
              "features": FEATURE_SETS["main"], "val_mape": best["val_mape"],
              "baseline_val_mape": base["plausible"]["mape"],
              "val_improvement_vs_baseline": best["val_improvement_vs_baseline"],
              "reason": f"lowest validation MAPE ({best['val_mape']:.4f}) of {len(main_rows)} settings with the main features",
              "secondary_question": {
                  "val_mape_main": by_fs["main"]["val_mape"],
                  "val_mape_no_timing": by_fs["no_timing"]["val_mape"],
                  "val_mape_with_month": by_fs["with_month"]["val_mape"],
                  "year_helps": by_fs["main"]["val_mape"] < by_fs["no_timing"]["val_mape"],
                  "month_helps": by_fs["with_month"]["val_mape"] < by_fs["main"]["val_mape"]}}
    mlflow.log_params({"chosen_setting": chosen["setting"], "chosen_feature_set": "main"})
    mlflow.log_metrics({"chosen_val_mape": best["val_mape"],
                        "chosen_val_improvement_vs_baseline": best["val_improvement_vs_baseline"]})
    write(out, "splits.json", splits)
    write(out, "leaderboard.json", {"baseline": base, "runs": board})
    write(out, "chosen.json", chosen)
    write(out, "environment.json", environment())
    print(f"\nCHOSEN: {chosen['setting']} with the main features - {chosen['reason']}")
    print(f"validation improvement vs baseline: {best['val_improvement_vs_baseline']:.1%}")
    print("secondary question:", json.dumps(chosen["secondary_question"]))


# ----------------------------------------------------------------------------------------------
# Mode 2: final fit and the one holdout evaluation
# ----------------------------------------------------------------------------------------------
def slice_table(frame, y, p_model, p_base, key):
    rows = []
    for value, idx in frame.groupby(key, observed=True, dropna=False).indices.items():
        m, b = scores(y[idx], p_model[idx]), scores(y[idx], p_base[idx])
        rows.append({"slice": key, "value": str(value), "n": m["n"], "model_mape": m["mape"],
                     "baseline_mape": b["mape"], "model_mae": m["mae"], "model_median_ratio": m["median_ratio"]})
    return sorted(rows, key=lambda r: -r["n"])


def final(args, df, base_table, data_hash, out):
    if args.setting not in SETTINGS:
        raise SystemExit(f"--setting must be one of {sorted(SETTINGS)} (take it from the validate job's chosen.json)")
    features = FEATURE_SETS[args.feature_set]
    train = df[(df["split"] == "train") & df["plausible_row"]]
    test = df[df["split"] == "test"].reset_index(drop=True)
    if train["contract_year"].max() > 2021 or test["contract_year"].min() < 2022:
        raise SystemExit("split check failed: train must end in 2021 and test start in 2022")
    ok = test["plausible_row"].to_numpy()

    rates = dict(zip(base_table["area_name_en"], base_table["median_rent_per_m2_train"]))
    overall = float(base_table["overall_median_rent_per_m2_train"].iloc[0])

    splits = {"mode": "final", "rule": "split column of the snapshot: train 2010-2021 (plausible rows), test 2022-2023",
              "n_train": len(train), "n_test": len(test), "n_test_plausible": int(ok.sum()),
              "membership_sha256": {"train": membership(train), "test": membership(test)},
              "data_sha256": data_hash}
    mlflow.log_params({"mode": "final", "setting": args.setting, "feature_set": args.feature_set,
                       "features": ",".join(features), "params": json.dumps(SETTINGS[args.setting], sort_keys=True),
                       "seed": args.seed, "data_sha256": data_hash, "git_commit": args.git_commit,
                       "n_train": len(train), "n_test": len(test), "primary_rows": PRIMARY_ROWS,
                       "baseline": "dld_rents_baseline_area_v1 (training years, plausible rows)",
                       "train_membership_sha256": splits["membership_sha256"]["train"],
                       "test_membership_sha256": splits["membership_sha256"]["test"]})
    mlflow.set_tags({"git_commit": args.git_commit, "data_sha256": data_hash})

    model, secs, rounds = fit(SETTINGS[args.setting], features, train, args.seed)
    X_test = prepare(test, features)
    y = test[TARGET].to_numpy(float)
    p_model = model.predict(X_test)
    p_base = baseline_predict(test, rates, overall)

    res = {}
    for view, mask in (("all", np.ones(len(test), bool)), ("plausible", ok)):
        m, b = scores(y[mask], p_model[mask]), scores(y[mask], p_base[mask])
        res[view] = {"model": m, "baseline": b, "improvement": improvement(b["mape"], m["mape"])}
    primary = res[PRIMARY_ROWS]
    verdict = {"hypothesis": "model MAPE at least 20% lower than the area-median baseline on 2022-2023",
               "primary_rows": PRIMARY_ROWS, "model_mape": primary["model"]["mape"],
               "baseline_mape": primary["baseline"]["mape"], "improvement": primary["improvement"],
               "threshold": HYPOTHESIS_MIN_IMPROVEMENT,
               "supported": bool(primary["improvement"] >= HYPOTHESIS_MIN_IMPROVEMENT),
               "also_supported_on_all_rows": bool(res["all"]["improvement"] >= HYPOTHESIS_MIN_IMPROVEMENT)}

    # Error slices on the primary rows (Phase-0 risk: rising rents after the training years).
    t_ok, y_ok, pm_ok, pb_ok = test[ok].reset_index(drop=True), y[ok], p_model[ok], p_base[ok]
    t_ok = t_ok.assign(
        bedrooms_bucket=t_ok["bedrooms"].map(lambda b: "unknown" if pd.isna(b) else ("6+" if b >= 6 else str(int(b)))),
        size_bucket=pd.cut(t_ok["size_m2"], [0, 50, 100, 200, 500, np.inf],
                           labels=["<=50", "50-100", "100-200", "200-500", ">500"]).astype(str),
        area_seen=np.where(t_ok["area_name_en"].isin(set(train["area_name_en"])), "seen in training", "unseen"))
    slices = []
    for key in ("contract_year", "property_type_group", "reg_type", "bedrooms_bucket", "size_bucket", "area_seen"):
        slices += slice_table(t_ok, y_ok, pm_ok, pb_ok, key)
    areas = slice_table(t_ok, y_ok, pm_ok, pb_ok, "area_name_en")
    big = [a for a in areas if a["n"] >= 1000]
    area_view = {"largest_10": big[:10], "worst_10_with_1000_rows": sorted(big, key=lambda a: -a["model_mape"])[:10]}

    # Representative errors: rows at chosen APE percentiles, plus the five largest.
    ape = np.abs(y_ok - pm_ok) / y_ok
    order = np.argsort(ape)
    picks = {f"p{q}": order[min(int(q / 100 * len(order)), len(order) - 1)] for q in (10, 50, 90, 99)}
    picks.update({f"worst_{i + 1}": order[-(i + 1)] for i in range(5)})
    cols = ["contract_id", "area_name_en", "property_type_group", "sub_type_group", "bedrooms", "size_m2",
            "reg_type", "contract_year"]
    examples = [{"which": k, **{c: native(t_ok.at[i, c]) for c in cols}, "true_rent": float(y_ok[i]),
                 "model_rent": float(pm_ok[i]), "baseline_rent": float(pb_ok[i]), "model_ape": float(ape[i])}
                for k, i in picks.items()]

    # Fixed rows for the offline-vs-deployed check: the 200 test contracts with the smallest id hash.
    h = test["contract_id"].map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    pick = h.sort_values(kind="stable").index[:200]
    check_rows = [{"contract_id": test.at[i, "contract_id"],
                   **{c: native(test.at[i, c]) for c in FEATURE_SETS["with_month"]},
                   "model_rent": float(p_model[i])} for i in pick]

    lat_mean, lat_p95 = time_single_rows(model, X_test, args.latency_rows)
    metrics = {"test_mape": primary["model"]["mape"], "test_mae": primary["model"]["mae"],
               "test_median_ape": primary["model"]["median_ape"], "test_median_ratio": primary["model"]["median_ratio"],
               "baseline_test_mape": primary["baseline"]["mape"], "baseline_test_mae": primary["baseline"]["mae"],
               "test_improvement": primary["improvement"],
               "test_mape_all_rows": res["all"]["model"]["mape"], "baseline_test_mape_all_rows": res["all"]["baseline"]["mape"],
               "test_improvement_all_rows": res["all"]["improvement"],
               "hypothesis_supported": float(verdict["supported"]), "fit_seconds": secs, "rounds": rounds,
               "latency_ms_per_row": lat_mean, "latency_p95_ms": lat_p95}
    for r in slices:
        if r["slice"] == "contract_year":
            metrics[f"test_mape_{r['value']}"] = r["model_mape"]

    # The model first (with the fitted encoder inside), then the evidence files and the metrics.
    mlflow.sklearn.log_model(model, "model", input_example=X_test.head(5))
    write(out, "splits.json", splits)
    write(out, "holdout.json", {"verdict": verdict, "results": res})
    write(out, "slices.json", {"slices": slices, "areas": area_view})
    write(out, "examples.json", examples)
    write(out, "check_rows.json", check_rows)
    write(out, "environment.json", environment())
    mlflow.log_metrics(metrics)

    print(f"train {len(train):,} rows (2010-2021), test {len(test):,} rows (2022-2023), {ok.sum():,} plausible")
    print(f"fit {secs:.1f}s, {rounds} rounds; single-row p95 {lat_p95:.2f} ms")
    for view in ("plausible", "all"):
        r = res[view]
        print(f"{view:9s} model MAPE {r['model']['mape']:.4f}  baseline MAPE {r['baseline']['mape']:.4f}"
              f"  improvement {r['improvement']:.1%}  model MAE {r['model']['mae']:.1f} AED")
    print(f"VERDICT ({PRIMARY_ROWS} rows): hypothesis {'SUPPORTED' if verdict['supported'] else 'NOT SUPPORTED'}"
          f" - improvement {verdict['improvement']:.1%} vs required {HYPOTHESIS_MIN_IMPROVEMENT:.0%}")
    for r in slices:
        if r["slice"] in ("contract_year", "property_type_group"):
            print(f"  {r['slice']:20s} {r['value']:10s} n={r['n']:7,d}  model {r['model_mape']:.4f}"
                  f"  baseline {r['baseline_mape']:.4f}  median pred/true {r['model_median_ratio']:.3f}")


def main():
    args = parse_args()
    data_hash = snapshot_fingerprint(args.data)
    print(f"snapshot verified: {data_hash}")
    df, base_table = load(args.data)
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    if args.mode == "validate":
        validate(args, df, data_hash, out)
    else:
        final(args, df, base_table, data_hash, out)


if __name__ == "__main__":
    main()
