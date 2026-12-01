"""fastapi_app.py - a FastAPI front end for the Azure ML managed online endpoint (Phase 2, optional extension).

The graded deployment is still the managed online endpoint ep-dubairent-60306080 (deployment blue,
dubai-rent-model:1). This app does not load the model. It gives the endpoint:
  GET  /          a small web form for the demo
  POST /predict   the same input contract as score.py, validated by pydantic, forwarded to Azure
  GET  /health    endpoint name, scoring URI host and a live test call
  GET  /docs      the interactive API page FastAPI generates

Run on the VM (after the endpoint is deployed):
    source ~/Lab-09/.env                      # sets RG and WS
    python3 -m uvicorn aml.fastapi_app:app --host 127.0.0.1 --port 8000
and on the laptop open an SSH tunnel:
    ssh -L 8000:localhost:8000 -i ./dsai3202_lab3 azureuser@<VM IP>
then browse http://localhost:8000

The endpoint key is read from Azure at start-up (az ml online-endpoint get-credentials), kept in memory
only, never logged, written or returned. The app listens on 127.0.0.1, so only the SSH tunnel reaches it.
Request handling (urllib, Bearer key, azureml-model-deployment header) follows Lab-10 lab10_common.py.
"""
import datetime as dt
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

ENDPOINT = os.environ.get("ENDPOINT_NAME", "ep-dubairent-60306080")
DEPLOYMENT = os.environ.get("DEPLOYMENT_NAME", "blue")
MAX_ROWS = 1000          # same limit as the endpoint's score.py
TIMEOUT_S = 30


def _az(*args):
    cmd = ["az", "ml", *args]
    for flag, env in (("-g", "RG"), ("-w", "WS")):
        if os.environ.get(env):
            cmd += [flag, os.environ[env]]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:4])} failed: {out.stderr.strip()[-300:]}")
    return out.stdout.strip()


def _endpoint_access():
    """Scoring URI and key. SCORING_URI / ENDPOINT_KEY env vars override (used for local tests)."""
    uri = os.environ.get("SCORING_URI") or _az("online-endpoint", "show", "-n", ENDPOINT,
                                               "--query", "scoring_uri", "-o", "tsv")
    key = os.environ.get("ENDPOINT_KEY") or _az("online-endpoint", "get-credentials", "-n", ENDPOINT,
                                                "--query", "primaryKey", "-o", "tsv")
    return uri, key


SCORING_URI, _KEY = _endpoint_access()
app = FastAPI(title="Dubai fair-rent API",
              description=f"FastAPI front end for Azure ML endpoint {ENDPOINT} (deployment {DEPLOYMENT}). "
                          "Send raw contract records; get the predicted fair monthly rent in AED.",
              version="1.0")


class Contract(BaseModel):
    """One raw contract record: the same fields the endpoint's score.py accepts."""
    id: Optional[str] = Field(None, description="Your own row id; returned so answers can be matched")
    area_name_en: str = Field(..., min_length=1, examples=["Jumeirah Village Circle"])
    property_type: str = Field(..., min_length=1, examples=["Flat"])
    property_sub_type: str = Field(..., min_length=1, examples=["1bed room+Hall"])
    size_m2: float = Field(..., gt=10, le=2000, description="Unit size in m2 (same limits as the cleaning rules)")
    reg_type: Literal["New", "Renew"] = "New"
    contract_start_date: str = Field(..., examples=["2023-06-01"], description="YYYY-MM-DD")

    @field_validator("contract_start_date")
    @classmethod
    def _iso_date(cls, v):
        dt.date.fromisoformat(v)       # raises -> 422 with a clear message
        return v


class PredictRequest(BaseModel):
    data: List[Contract] = Field(..., min_length=1, max_length=MAX_ROWS)


def _call_endpoint(payload):
    req = urllib.request.Request(
        SCORING_URI, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {_KEY}",
                 "azureml-model-deployment": DEPLOYMENT})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            body, status = r.read().decode(), r.status
    except urllib.error.HTTPError as e:
        body, status = e.read().decode(errors="replace"), e.code
    except urllib.error.URLError as e:
        raise HTTPException(502, f"Azure endpoint unreachable: {e.reason}. Is {ENDPOINT} deployed?")
    ms = round((time.perf_counter() - t0) * 1000, 1)
    try:
        out = json.loads(body)
        if isinstance(out, str):           # score.py returns a JSON string inside JSON
            out = json.loads(out)
    except ValueError:
        out = {"error": body[:500]}
    return status, out, ms


@app.post("/predict")
def predict(req: PredictRequest):
    """Validate the records, forward them to the Azure endpoint, return its answer plus round-trip time."""
    payload = {"data": [r.model_dump(exclude_none=True) for r in req.data]}
    status, out, ms = _call_endpoint(payload)
    if status != 200 or (isinstance(out, dict) and "error" in out):
        raise HTTPException(status_code=422 if status == 200 else 502,
                            detail={"azure_status": status, "azure_response": out})
    out["endpoint"] = ENDPOINT
    out["deployment"] = DEPLOYMENT
    out["round_trip_ms"] = ms
    return out


@app.get("/health")
def health():
    """Live check: one known record through the endpoint."""
    probe = {"data": [{"id": "health", "area_name_en": "Jumeirah Village Circle", "property_type": "Flat",
                       "property_sub_type": "1bed room+Hall", "size_m2": 75.0, "reg_type": "New",
                       "contract_start_date": "2023-06-01"}]}
    status, out, ms = _call_endpoint(probe)
    ok = status == 200 and isinstance(out, dict) and "predictions" in out
    return {"ok": ok, "endpoint": ENDPOINT, "deployment": DEPLOYMENT,
            "scoring_host": SCORING_URI.split("/")[2], "model": out.get("model") if ok else None,
            "round_trip_ms": ms, "azure_status": status}


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Dubai fair-rent estimate</title>
<style>body{font-family:system-ui,sans-serif;max-width:640px;margin:40px auto;padding:0 16px;color:#222}
label{display:block;margin-top:12px;font-size:14px}input,select{width:100%;padding:8px;font-size:15px;box-sizing:border-box}
button{margin-top:18px;padding:10px 18px;font-size:15px;cursor:pointer}#out{margin-top:20px;padding:14px;border-radius:8px;background:#f3f3f0;white-space:pre-wrap}
.big{font-size:28px;font-weight:600}.small{color:#666;font-size:13px}</style></head><body>
<h2>Dubai fair monthly rent</h2><p class="small">FastAPI front end &rarr; Azure ML endpoint <b>__EP__</b> (deployment <b>__DEP__</b>)</p>
<form id="f">
<label>Area <input name="area_name_en" value="Jumeirah Village Circle" required></label>
<label>Property type <select name="property_type"><option>Flat</option><option>Villa</option><option>Studio</option></select></label>
<label>Sub-type <input name="property_sub_type" value="1bed room+Hall" required></label>
<label>Size (m&sup2;) <input name="size_m2" type="number" step="0.1" value="75" required></label>
<label>Registration <select name="reg_type"><option>New</option><option>Renew</option></select></label>
<label>Contract start date <input name="contract_start_date" type="date" value="2023-06-01" required></label>
<button>Estimate rent</button></form><div id="out" hidden></div>
<script>
document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  const rec = Object.fromEntries(new FormData(e.target)); rec.size_m2 = parseFloat(rec.size_m2); rec.id = 'form-1';
  const out = document.getElementById('out'); out.hidden = false; out.textContent = 'Asking Azure...';
  const r = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({data:[rec]})});
  const j = await r.json();
  if (!r.ok) { out.textContent = 'Rejected (' + r.status + '):\\n' + JSON.stringify(j.detail, null, 2); return; }
  out.innerHTML = '<div class="big">' + j.predictions[0].toLocaleString(undefined,{maximumFractionDigits:0}) + ' AED / month</div>'
    + '<div class="small">model ' + j.model + ' &middot; ' + j.endpoint + '/' + j.deployment + ' &middot; ' + j.round_trip_ms + ' ms</div>';
};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE.replace("__EP__", ENDPOINT).replace("__DEP__", DEPLOYMENT)
