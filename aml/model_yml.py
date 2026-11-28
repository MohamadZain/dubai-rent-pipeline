"""model_yml.py - write the registration file for the final job's model (Phase 2, Stage 4).

    python3 aml/model_yml.py                     # reads docs/evidence/phase2/final/job_name.txt, version 1
    python3 aml/model_yml.py --job <final-job> --version 1

Adapted from Lab-9 project/model_yml.py: nothing is typed by hand. The tags come from
  - the final job in Azure ML (az ml job show): status, git commit, setting, data asset, environment
  - the evidence that job wrote (docs/evidence/phase2/final/): data hash, split membership, holdout metrics
  - the validate job's chosen.json (docs/evidence/phase2/validate/): the hyperparameters and why
  - the retained snapshot record (docs/evidence/phase2/data_snapshot.json): feature version, Delta versions
Writes aml/model-v<version>.yml. You then run: az ml model create -f aml/model-v<version>.yml
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EV = REPO / "docs" / "evidence" / "phase2"
NAME = "dubai-rent-model"


def az_job(name):
    cmd = ["az", "ml", "job", "show", "-n", name, "-o", "json"]
    for flag, env in (("-g", "RG"), ("-w", "WS")):
        if os.environ.get(env):
            cmd += [flag, os.environ[env]]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise SystemExit(f"az ml job show failed for {name}: {out.stderr.strip()[-300:]}")
    return json.loads(out.stdout)


def asset_label(ref):
    """'azureml:name:1' or an ARM id '.../<kind>/name/versions/1' -> 'name:1'."""
    ref = str(ref or "")
    if "/versions/" in ref:
        head, ver = ref.rstrip("/").rsplit("/versions/", 1)
        return f"{head.rsplit('/', 1)[-1]}:{ver}"
    return ref.removeprefix("azureml:")


def literal(inputs, key):
    """A literal job input; the CLI shows it as a plain value or as {'value': ...}."""
    v = inputs.get(key, "")
    return str(v.get("value", "")) if isinstance(v, dict) else str(v)


def read(path):
    return json.loads(path.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="")
    ap.add_argument("--version", default="1")
    a = ap.parse_args()
    job_name = a.job or (EV / "final" / "job_name.txt").read_text().strip()
    validate_job = (EV / "validate" / "job_name.txt").read_text().strip()

    job = az_job(job_name)
    if job.get("status") != "Completed":
        raise SystemExit(f"STOP: job {job_name} is {job.get('status')}, not Completed")
    if job.get("display_name") != "dubai-rent-final":
        raise SystemExit(f"STOP: {job_name} is '{job.get('display_name')}', not the final job")
    inputs = job.get("inputs") or {}
    val = lambda k: literal(inputs, k)
    data_asset = asset_label((inputs.get("data") or {}).get("path", ""))
    commit = val("git_commit")
    if not commit or commit == "unknown":
        raise SystemExit("STOP: the job has no git_commit input; it was not submitted with aml/submit.sh")

    holdout = read(EV / "final" / "holdout.json")
    splits = read(EV / "final" / "splits.json")
    chosen = read(EV / "validate" / "chosen.json")
    snap = read(EV / "data_snapshot.json")
    if splits.get("data_sha256") != snap.get("snapshot_sha256"):
        raise SystemExit("STOP: the final job's data hash differs from the retained snapshot")
    if val("setting") != chosen["setting"]:
        raise SystemExit(f"STOP: the job used setting {val('setting')}, chosen.json says {chosen['setting']}")
    slices = read(EV / "final" / "slices.json")["slices"]
    year = {r["value"]: r for r in slices if r["slice"] == "contract_year"}
    v, r = holdout["verdict"], holdout["results"]
    p_ok, p_all = r["plausible"], r["all"]
    median_impr = (p_ok["baseline"]["median_ape"] - p_ok["model"]["median_ape"]) / p_ok["baseline"]["median_ape"]
    r4 = lambda x: str(round(float(x), 4))

    tags = {
        # code, run and data lineage
        "git_commit": commit,
        "training_job": job_name,
        "validate_job": validate_job,
        "data_asset": data_asset,
        "data_sha256": splits["data_sha256"],
        "feature_version": snap["feature_version"],
        "features_table": snap["features_source_table"],
        "features_delta_version": str(snap["features_delta_version"]),
        "baseline_table": snap["baseline_source_table"],
        "baseline_delta_version": str(snap["baseline_delta_version"]),
        "train_membership_sha256": splits["membership_sha256"]["train"],
        "test_membership_sha256": splits["membership_sha256"]["test"],
        "split_rule": splits["rule"],
        "environment": asset_label(job.get("environment", "")),
        # model
        "algorithm": "HistGradientBoostingRegressor on log(monthly rent), inside TransformedTargetRegressor",
        "setting": chosen["setting"],
        "hyperparameters": json.dumps(chosen["params"], sort_keys=True),
        "seed": val("seed"),
        "features": ",".join(chosen["features"]),
        "preprocessing": "OrdinalEncoder for area_name_en, property_type_group, sub_type_group, reg_type (fitted on training rows, inside the model)",
        "input": "feature columns; raw records go through aml/dubai_features.py raw_to_features",
        "chosen_because": chosen["reason"],
        # metrics (holdout 2022-2023, plausible rows unless stated)
        "test_mape": r4(p_ok["model"]["mape"]),
        "baseline_test_mape": r4(p_ok["baseline"]["mape"]),
        "test_improvement": r4(p_ok["improvement"]),
        "test_median_ape": r4(p_ok["model"]["median_ape"]),
        "baseline_test_median_ape": r4(p_ok["baseline"]["median_ape"]),
        "test_median_ape_improvement": r4(median_impr),
        "test_mae_aed": str(round(p_ok["model"]["mae"], 1)),
        "test_mape_all_rows": r4(p_all["model"]["mape"]),
        "test_mape_2022": r4(year["2022"]["model_mape"]),
        "test_mape_2023": r4(year["2023"]["model_mape"]),
        "median_pred_over_true_2022": r4(year["2022"]["model_median_ratio"]),
        "median_pred_over_true_2023": r4(year["2023"]["model_median_ratio"]),
        "val_mape": r4(chosen["val_mape"]),
        "hypothesis_supported": str(v["supported"]).lower(),
        # limitations
        "limitations": ("Under-predicts years after the training range (median pred/true "
                        f"{year['2022']['model_median_ratio']:.2f} in 2022, {year['2023']['model_median_ratio']:.2f} in 2023): "
                        "trees cannot extrapolate contract_year beyond 2021. Trained and judged on plausible rows; "
                        "unseen areas fall back to the missing-category branch. Validation-only choice of 3 settings; "
                        "early stopping did not trigger."),
        "stage": "candidate",
    }
    desc = (f"Fair monthly rent (AED) for Dubai Ejari contracts. {chosen['setting']} HistGradientBoosting trained on "
            f"2010-2021 from {data_asset}; 2022-2023 holdout MAPE {r4(p_ok['model']['mape'])} vs baseline "
            f"{r4(p_ok['baseline']['mape'])}. From job {job_name}, commit {commit[:7]}.")
    lines = ["$schema: https://azuremlschemas.azureedge.net/latest/model.schema.json",
             f"name: {NAME}", f"version: {a.version}", "type: mlflow_model",
             f"path: azureml://jobs/{job_name}/outputs/artifacts/paths/model/",
             f"description: {json.dumps(desc)}", "tags:"]
    lines += [f"  {k}: {json.dumps(str(t))}" for k, t in tags.items()]
    out = REPO / "aml" / f"model-v{a.version}.yml"
    out.write_text("# Written by aml/model_yml.py from the final job and its evidence. Do not edit by hand.\n"
                   + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote aml/model-v{a.version}.yml - next: az ml model create -f aml/model-v{a.version}.yml -g $RG -w $WS")


if __name__ == "__main__":
    main()
