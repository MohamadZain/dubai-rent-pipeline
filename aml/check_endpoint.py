"""check_endpoint.py - deployment validation for ep-dubairent-60306080 (Phase 2, Stage 6).

    python3 aml/check_endpoint.py functional     # valid and invalid requests, inputs/outputs/model version saved
    python3 aml/check_endpoint.py same           # saved model vs deployed service on identical fixed inputs
    python3 aml/check_endpoint.py latency        # client-observed latency, one record per request
    python3 aml/check_endpoint.py all            # the three, in that order

Adapted from Lab-10 project/lab10_common.py (Endpoint.post: urllib, Bearer key, the
azureml-model-deployment header), same_input_check.py (match rows by id, declared tolerance) and
traffic_check.py (client p95 against a target). Evidence goes to docs/evidence/phase2/deploy/.
The key is read from Azure into memory for this run only; it is never printed or written.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

AML = Path(__file__).resolve().parent
REPO = AML.parent
EV = REPO / "docs" / "evidence" / "phase2" / "deploy"
ENDPOINT = "ep-dubairent-60306080"
MODEL = "dubai-rent-model:1"
TOLERANCE_AED = 0.01            # both routes round to 2 decimals; identical maths gives 0.00
LATENCY_TARGET_MS = 1000.0      # client p95, one record per request (Lab-10 target)
GOOD = {"area_name_en": "Al Barsha South Fourth", "property_type": "Flat", "property_sub_type": "1bed room+Hall",
        "size_m2": 75, "reg_type": "New", "contract_start_date": "2023-06-01"}


def az(*args):
    cmd = ["az", "ml", *args]
    for flag, env in (("-g", "RG"), ("-w", "WS")):
        if os.environ.get(env):
            cmd += [flag, os.environ[env]]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if out.returncode != 0:
        raise SystemExit(f"az ml {' '.join(args[:2])} failed: {out.stderr.strip()[-300:]}")
    return out.stdout.strip()


class Endpoint:
    def __init__(self):
        self.uri = az("online-endpoint", "show", "-n", ENDPOINT, "--query", "scoring_uri", "-o", "tsv")
        self.key = az("online-endpoint", "get-credentials", "-n", ENDPOINT, "--query", "primaryKey", "-o", "tsv")
        if not self.uri.startswith("https://") or len(self.key) < 30:
            raise SystemExit("could not read the endpoint URL or key: is the endpoint up?")

    def post(self, body: bytes, timeout=60):
        """Send raw bytes (so broken bodies can be tested). Returns (status, deployment, body, ms)."""
        req = urllib.request.Request(self.uri, data=body, method="POST",
                                     headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                status, dep, text = r.status, r.headers.get("azureml-model-deployment", ""), r.read().decode()
        except urllib.error.HTTPError as e:
            status, dep, text = e.code, e.headers.get("azureml-model-deployment", ""), e.read().decode(errors="replace")
        ms = (time.perf_counter() - t0) * 1000
        try:
            parsed = json.loads(text)
            if isinstance(parsed, str):          # a JSON string holding JSON
                parsed = json.loads(parsed)
        except ValueError:
            parsed = {"raw": text[:500]}
        return status, dep, parsed, ms

    def score(self, rows, timeout=60):
        return self.post(json.dumps({"data": rows}).encode(), timeout)


def save(name, obj):
    EV.mkdir(parents=True, exist_ok=True)
    (EV / name).write_text(json.dumps(obj, indent=2, default=str) + "\n")
    print(f"wrote docs/evidence/phase2/deploy/{name}")


# ----------------------------------------------------------------------------------------------
# 1. Functional checks
# ----------------------------------------------------------------------------------------------
def functional(ep):
    variant = dict(GOOD, property_sub_type="1 Bed Rooms + Hall", area_name_en="al barsha  south fourth", reg_type="new")
    unknown = dict(GOOD, area_name_en="JVC", property_sub_type="Penthouse", contract_start_date="2026-01-01")
    sample = json.loads((AML / "sample-request.json").read_text())
    cases = [
        # name, body, expect ("ok" or "error"), what it shows
        ("valid_sample", json.dumps(sample), "ok", "two real-label records, with ids"),
        ("valid_exact", json.dumps({"data": [GOOD]}), "ok", "one record with exact trained labels"),
        ("valid_spelling_variant", json.dumps({"data": [variant]}), "ok", "same record typed differently: normalised, same prediction"),
        ("valid_unknown_labels", json.dumps({"data": [unknown]}), "ok", "unseen area and sub-type, future year: predicted with warnings"),
        ("invalid_empty_body", "", "error", "check 1: no body"),
        ("invalid_not_json", "{not json", "error", "check 2: not JSON"),
        ("invalid_no_data_key", json.dumps({"rows": [GOOD]}), "error", "check 3: wrong shape"),
        ("invalid_too_many_rows", json.dumps({"data": [GOOD] * 1001}), "error", "check 3: over 1000 records"),
        ("invalid_missing_field", json.dumps({"data": [{k: v for k, v in GOOD.items() if k != "size_m2"}]}), "error", "check 4: size_m2 missing"),
        ("invalid_wrong_type", json.dumps({"data": [dict(GOOD, size_m2="big")]}), "error", "check 5: text where a number belongs"),
        ("invalid_size_out_of_range", json.dumps({"data": [dict(GOOD, size_m2=930000000)]}), "error", "check 5: a Phase-1 data-entry size"),
        ("invalid_reg_type", json.dumps({"data": [dict(GOOD, reg_type="Monthly")]}), "error", "check 5: not New/Renew"),
        ("invalid_date_format", json.dumps({"data": [dict(GOOD, contract_start_date="01/06/2023")]}), "error", "check 5: date not YYYY-MM-DD"),
    ]
    results, passed = [], 0
    for name, body, expect, what in cases:
        status, dep, out, ms = ep.post(body.encode())
        has_pred = isinstance(out, dict) and "predictions" in out
        has_err = isinstance(out, dict) and "error" in out
        ok = status == 200 and ((expect == "ok" and has_pred and out.get("model") == MODEL
                                 and len(out["predictions"]) == out.get("n"))
                                or (expect == "error" and has_err and not has_pred))
        passed += ok
        shown_in = (body[:400] + " ...") if len(body) > 400 else body
        results.append({"case": name, "shows": what, "expect": expect, "http_status": status,
                        "served_by": dep, "passed": ok, "ms": round(ms, 1),
                        "input": shown_in if name != "invalid_too_many_rows" else "1001 copies of the valid_exact record",
                        "output": {k: v for k, v in out.items() if k not in ("expected_fields", "accepted_property_sub_type")}
                                  if isinstance(out, dict) else out})
        msg = out.get("error") if has_err else f"predictions {out.get('predictions')}" if has_pred else out
        print(f"{'PASS' if ok else 'FAIL'}  {name:26s} HTTP {status} {dep:5s} {str(msg)[:110]}")
    same_pred = (results[1]["output"].get("predictions") == results[2]["output"].get("predictions"))
    print(f"spelling variant gives the same prediction as the exact labels: {same_pred}")
    contract = ep.post(b"")[2]
    save("functional_tests.json", {"endpoint": ENDPOINT, "model": MODEL, "passed": passed, "total": len(cases),
                                   "variant_same_prediction": same_pred,
                                   "published_contract": {k: v for k, v in contract.items() if k != "error"},
                                   "cases": results})
    print(f"RESULT: {passed}/{len(cases)} functional checks passed")
    return passed == len(cases) and same_pred


# ----------------------------------------------------------------------------------------------
# 2. Saved model vs deployed service, identical inputs
# ----------------------------------------------------------------------------------------------
def raw_record(row):
    """A check row's features -> the raw record a caller would send (exact trained labels)."""
    sub = row["sub_type_group"]
    if sub == "other":   # a label the model groups as "other", keeping the row's bedroom count
        sub = "Penthouse" if row["bedrooms"] is None else f"{int(row['bedrooms'])} bed rooms+hall+other"
    return {"id": row["contract_id"], "area_name_en": row["area_name_en"], "property_type": row["property_type_group"],
            "property_sub_type": sub, "size_m2": row["size_m2"], "reg_type": row["reg_type"],
            "contract_start_date": f"{int(row['contract_year'])}-{int(row['contract_month']):02d}-01"}


def same(ep):
    rows = json.loads((REPO / "docs/evidence/phase2/final/check_rows.json").read_text())
    usable = [r for r in rows if 10 < float(r["size_m2"]) <= 2000]
    records = [raw_record(r) for r in usable]
    payload = json.dumps({"data": records})

    # Route 1: the registered model, downloaded by load_model.py, run through the same score.py on this VM.
    model_dir = next((REPO / "runs").glob("dubai-rent-model-v1/**/MLmodel"), None)
    if model_dir is None:
        raise SystemExit("run python3 aml/load_model.py first: it downloads dubai-rent-model:1 to runs/")
    os.environ["AZUREML_MODEL_DIR"] = str(model_dir.parent)
    os.environ["MODEL_LABEL"] = MODEL
    sys.path.insert(0, str(AML))
    import score as local_score
    local_score.init()
    local = local_score.run(payload)
    # Route 2: the deployed service, the same records in batches of 100.
    deployed, served = {}, set()
    for i in range(0, len(records), 100):
        status, dep, out, _ = ep.score(records[i:i + 100])
        if status != 200 or "predictions" not in out:
            raise SystemExit(f"endpoint batch {i // 100 + 1} failed: HTTP {status} {str(out)[:200]}")
        deployed.update(zip(out["ids"], out["predictions"]))
        served.add(f"{dep} {out['model']}")

    loc = dict(zip(local["ids"], local["predictions"]))
    matched = [i for i in loc if i in deployed]
    diffs = {i: abs(loc[i] - deployed[i]) for i in matched}
    evaluated = {r["contract_id"]: r["model_rent"] for r in usable}
    exact_rows = [r["contract_id"] for r in usable if r["sub_type_group"] != "other"]
    vs_eval = max(abs(loc[i] - evaluated[i]) for i in exact_rows) if exact_rows else float("nan")
    result = {
        "endpoint": ENDPOINT, "model": MODEL, "served_by": sorted(served),
        "inputs": "fixed holdout check rows from the final job (docs/evidence/phase2/final/check_rows.json), "
                  "as raw records; rows with size outside the accepted 10-2000 m2 removed",
        "rows_fixed": len(rows), "rows_sent": len(records), "matched_by_id": len(matched),
        "tolerance_aed": TOLERANCE_AED, "max_abs_difference_aed": max(diffs.values()),
        "same": len(matched) == len(records) and max(diffs.values()) <= TOLERANCE_AED,
        "local_vs_evaluated_max_abs_aed": vs_eval,
        "rows": [{"id": i, "local": loc[i], "endpoint": deployed[i], "abs_diff": round(diffs[i], 4)} for i in matched],
    }
    print(f"fixed rows {len(rows)}, sent {len(records)} (size within 10-2000 m2), matched by id {len(matched)}")
    print(f"largest |local - endpoint| {result['max_abs_difference_aed']:.4f} AED (tolerance {TOLERANCE_AED} AED)")
    print(f"local route vs the final job's own predictions (exact-label rows): max {vs_eval:.4f} AED")
    print(f"served by: {sorted(served)}")
    save("same_input_check.json", result)
    print(f"RESULT: {'SAME' if result['same'] else 'DIFFERENT'} - the deployment answers as the registered model does")
    return result["same"]


# ----------------------------------------------------------------------------------------------
# 3. Client-observed latency
# ----------------------------------------------------------------------------------------------
def latency(ep, n):
    rows = json.loads((REPO / "docs/evidence/phase2/final/check_rows.json").read_text())
    records = [raw_record(r) for r in rows if 10 < float(r["size_m2"]) <= 2000]
    for r in records[:5]:                      # warm-up, not timed
        ep.score([r])
    ms, fails = [], 0
    t0 = time.perf_counter()
    for i in range(n):
        status, _, out, t = ep.score([records[i % len(records)]])
        if status == 200 and "predictions" in out:
            ms.append(t)
        else:
            fails += 1
    wall = time.perf_counter() - t0
    a = np.array(ms)
    result = {"endpoint": ENDPOINT, "model": MODEL, "measured_from": "the VM, one record per request, sequential",
              "requests": n, "successful": len(ms), "failures": fails, "wall_seconds": round(wall, 1),
              "throughput_rps": round(len(ms) / wall, 2),
              "p50_ms": round(float(np.percentile(a, 50)), 1), "p95_ms": round(float(np.percentile(a, 95)), 1),
              "p99_ms": round(float(np.percentile(a, 99)), 1), "max_ms": round(float(a.max()), 1),
              "mean_ms": round(float(a.mean()), 1), "target_p95_ms": LATENCY_TARGET_MS,
              "target_met": bool(np.percentile(a, 95) <= LATENCY_TARGET_MS and fails == 0),
              "instance": "1 x Standard_DS2_v2", "model_compute_p95_ms_in_training_job": 12.5}
    print(f"{n} single-record requests: {len(ms)} ok, {fails} failed, {result['throughput_rps']} requests/s")
    print(f"client latency p50 {result['p50_ms']} ms, p95 {result['p95_ms']} ms, max {result['max_ms']} ms "
          f"(target p95 {LATENCY_TARGET_MS:g} ms)")
    save("latency.json", result)
    print(f"RESULT: target {'MET' if result['target_met'] else 'NOT MET'}")
    return result["target_met"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["functional", "same", "latency", "all"])
    ap.add_argument("--n", type=int, default=200, help="latency: number of timed requests")
    a = ap.parse_args()
    ep = Endpoint()
    print(f"endpoint {ENDPOINT}: {ep.uri}  (key read, {len(ep.key)} characters, not stored)\n")
    ok = True
    if a.check in ("functional", "all"):
        ok &= functional(ep); print()
    if a.check in ("same", "all"):
        ok &= same(ep); print()
    if a.check in ("latency", "all"):
        ok &= latency(ep, a.n)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
