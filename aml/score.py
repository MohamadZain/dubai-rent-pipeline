"""score.py - the scoring contract for dubai-rent-model (Phase 2, Stage 5).

Adapted from Lab-10 project/score.py: init() loads the model once from AZUREML_MODEL_DIR; run()
checks every request in numbered steps and answers bad input with an "error" instead of crashing.
Changed for this project: the endpoint accepts RAW contract records (text and numbers), maps
spelling variants to the trained labels, computes the features with aml/dubai_features.py (the same
rules training used), and returns monthly rent in AED.

Request:
  {"data": [{"id": "optional", "area_name_en": "Al Barsha South Fourth", "property_type": "Flat",
             "property_sub_type": "1bed room+Hall", "size_m2": 75, "reg_type": "New",
             "contract_start_date": "2023-06-01"}, ...]}            at most 1000 records
Response:
  {"predictions": [3477.12, ...], "unit": "AED per month", "model": "dubai-rent-model:1", "n": 1,
   "ids": [...]            if any record had an id
   "normalised": {...}     row -> spelling changes made, if any
   "warnings": {...}}      row -> fields the model did not recognise, if any
On bad input: {"error": "...", "expected_fields": {...}, ...}  - no prediction for any record.
"""
import json
import logging
import os

import mlflow.sklearn
import numpy as np
import pandas as pd

from dubai_features import (MIN_SIZE_M2, RAW_FIELDS, REG_TYPES, canonicalise, frequent_sub_types,
                            known_areas, model_features, prepare, raw_to_features)

log = logging.getLogger("score")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log.setLevel(logging.INFO)

MAX_ROWS = 1000                 # more than this is a batch job, not an HTTP call
MAX_SIZE_M2 = 2000.0            # Phase 1 flags larger sizes as data-entry errors; the model never trained on them
YEARS = (2010, 2030)            # trained on 2010-2021, evaluated on 2022-2023
EVALUATED_LAST_YEAR = 2023

model = None
features = []
frequent = set()
model_label = "dubai-rent-model:?"


def _find_mlmodel(root):
    for dirpath, _dirs, files in os.walk(root):
        if "MLmodel" in files:
            return dirpath
    return None


def _label_from_path(root):
    parts = [p for p in root.split(os.sep) if p]
    if "azureml-models" in parts:
        i = parts.index("azureml-models")
        if len(parts) > i + 2:
            return f"{parts[i + 1]}:{parts[i + 2]}"
    return "dubai-rent-model:?"


def init():
    """Load the model once. Any error here means the deployment never becomes ready."""
    global model, features, frequent, model_label
    root = os.getenv("AZUREML_MODEL_DIR", ".")
    path = _find_mlmodel(root)
    if path is None:
        raise FileNotFoundError(f"no MLmodel file under AZUREML_MODEL_DIR={root}: {os.listdir(root)}")
    model = mlflow.sklearn.load_model(path)
    features = model_features(model)
    frequent = frequent_sub_types(model)
    model_label = os.getenv("MODEL_LABEL") or _label_from_path(root)
    log.info("init: loaded %s from %s; features %s; %d areas, %d sub-type labels",
             model_label, path, features, len(known_areas(model)), len(frequent))


def _contract():
    return {"expected_fields": {k: v.__name__ for k, v in RAW_FIELDS.items()},
            "accepted_property_sub_type": sorted(frequent),
            "reg_type": list(REG_TYPES), "size_m2": f"number, {MIN_SIZE_M2:g} < size <= {MAX_SIZE_M2:g}",
            "contract_start_date": "YYYY-MM-DD", "max_records": MAX_ROWS}


def _error(message, **extra):
    out = {"error": message, **_contract(), **extra}
    log.warning("rejected request: %s", message)
    return out


def run(raw_data):
    # 1. Is there a body at all?
    if raw_data is None or not str(raw_data).strip():
        return _error('empty body: send {"data": [{...}, ...]}')
    # 2. Is it JSON?
    try:
        payload = json.loads(raw_data)
    except (ValueError, TypeError) as exc:
        return _error(f"body is not valid JSON: {exc}")
    # 3. Is it the published shape?
    if not isinstance(payload, dict) or "data" not in payload:
        return _error("missing top-level key 'data'")
    rows = payload["data"]
    if not isinstance(rows, list) or not rows:
        return _error("'data' must be a non-empty list of objects")
    if len(rows) > MAX_ROWS:
        return _error(f"too many records: {len(rows)} (max {MAX_ROWS} per request); split the request",
                      rows_received=len(rows))
    if not all(isinstance(r, dict) for r in rows):
        return _error("every item in 'data' must be an object of field: value")
    # 4. Are all the fields there?
    missing = [f for f in RAW_FIELDS if any(f not in r or r[f] is None for r in rows)]
    if missing:
        return _error(f"missing field(s): {', '.join(missing)}", missing=missing)
    # 5. Are the values the right type and in range?
    df = pd.DataFrame(rows)
    bad = {}
    for f in ("area_name_en", "property_type", "property_sub_type", "reg_type", "contract_start_date"):
        not_text = df[f].map(lambda v: not isinstance(v, str) or not v.strip())
        if not_text.any():
            bad[f] = f"expected non-empty text, got {df[f][not_text].iloc[0]!r}"
    size = pd.to_numeric(df["size_m2"].map(lambda v: v if not isinstance(v, bool) else None), errors="coerce")
    bad_size = size.isna() | ~np.isfinite(size.astype(float)) | (size <= MIN_SIZE_M2) | (size > MAX_SIZE_M2)
    if bad_size.any():
        bad["size_m2"] = f"expected a number above {MIN_SIZE_M2:g} and at most {MAX_SIZE_M2:g}, got {df['size_m2'][bad_size].iloc[0]!r}"
    if "reg_type" not in bad:
        bad_reg = ~df["reg_type"].str.strip().str.capitalize().isin(REG_TYPES)
        if bad_reg.any():
            bad["reg_type"] = f"expected New or Renew, got {df['reg_type'][bad_reg].iloc[0]!r}"
    if "contract_start_date" not in bad:
        dates = pd.to_datetime(df["contract_start_date"].str.strip(), format="%Y-%m-%d", errors="coerce")
        bad_date = dates.isna() | (dates.dt.year < YEARS[0]) | (dates.dt.year > YEARS[1])
        if bad_date.any():
            bad["contract_start_date"] = (f"expected YYYY-MM-DD between {YEARS[0]} and {YEARS[1]}, "
                                          f"got {df['contract_start_date'][bad_date].iloc[0]!r}")
    if bad:
        detail = "; ".join(f"{k}: {v}" for k, v in bad.items())
        return _error(f"invalid value(s): {detail}", invalid=bad)
    df["size_m2"] = size.astype(float)
    df["contract_start_date"] = df["contract_start_date"].str.strip()

    # 6. Map spelling to the trained labels, compute the features, predict.
    canon, changes, warnings = canonicalise(df[list(RAW_FIELDS)], model)
    years = pd.to_datetime(canon["contract_start_date"], format="%Y-%m-%d").dt.year
    for i, y in enumerate(years):
        if y > EVALUATED_LAST_YEAR:
            warnings[i].append(f"contract year {y} is after the evaluated years (2022-2023); "
                               "the model treats it like its last training year, 2021")
    X = prepare(raw_to_features(canon, frequent), features)
    try:
        pred = model.predict(X)
    except Exception as exc:  # noqa: BLE001 - the message goes to the log; the caller gets a 500/424
        log.exception("predict failed")
        raise RuntimeError("model prediction failed; inspect deployment logs") from exc

    out = {"predictions": [round(float(p), 2) for p in pred], "unit": "AED per month",
           "model": model_label, "n": int(len(rows))}
    if any("id" in r for r in rows):
        out["ids"] = [r.get("id") for r in rows]
    if any(changes):
        out["normalised"] = {str(i): c for i, c in enumerate(changes) if c}
    if any(warnings):
        out["warnings"] = {str(i): w for i, w in enumerate(warnings) if w}
    log.info("scored n=%d model=%s normalised=%d warnings=%d", out["n"], model_label,
             sum(bool(c) for c in changes), sum(bool(w) for w in warnings))
    return out
