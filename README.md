# Predicting Fair Monthly Rent for Dubai Ejari Contracts

**Team:** Muzayyan Parkar (60305825), Mohamad Zain (60306080)
**Course:** DSAI3202, Project Phase 1 (data pipeline, ETL, catalog, EDA, features) and Phase 2 (modeling, validation, deployment)
**Submitted version:** git tag `phase2-v1` ([browse this version](../../tree/phase2-v1)). Phase 1 as submitted: tag `phase1-v1` ([browse](../../tree/phase1-v1)).

Phase 1 turns the 1.41 GB Dubai Land Department rent file into a cleaned, validated and catalogued
table of **3,569,746 residential Ejari contracts**, plus a versioned feature table and the baseline lookup.
Phase 2 trains a gradient-boosted model on it, tests the hypothesis on the untouched 2022–2023 contracts,
registers the model with its lineage and serves it from an Azure ML managed online endpoint.
**Hypothesis outcome: supported** (holdout MAPE 0.169 vs 0.444 for the area-median baseline, a 61.9% improvement).

**Contents.** Phase 1: [Project and hypothesis](#project-and-hypothesis) · [Dataset and architecture](#dataset-and-architecture) ·
[Run the pipeline](#run-the-pipeline) · [Results and features](#results-and-features) ·
[Phase 1 resource use](#phase-1-resource-use-contributions-and-reused-code).
Phase 2: [Overview](#phase-2-modeling-validation-and-deployment) · [Model and evaluation](#model-and-evaluation) ·
[Traceability and deployment](#traceability-and-deployment) · [Verification and resource use](#verification-and-resource-use) ·
[Contributions and reused code](#phase-2-contributions-and-reused-code) · [AI use](#ai-use)

---

# Phase 1: data pipeline, catalog, EDA and features

## Project and hypothesis

**Problem.** Tenants need to judge whether a quoted rent is fair before signing or renewing; landlords and
brokers need a competitive asking rent. We predict the **fair monthly rent (AED)** of a residential Ejari
contract from the property's details (supervised regression).

**Target.** `monthly_rent_aed = annual_amount / 12`. `annual_amount` already converts every contract to a
one-year value, so the monthly figure is comparable whatever the contract length. The model is trained on
`log_monthly_rent` because rents are heavily skewed (EDA: skewness 1,565 on the raw scale, 0.62 on the log scale).

**Baseline plan.** Predicted rent = property size (m²) × the area's median monthly rent per m², computed
from the **training years only**; areas not seen in training use the overall training median. This lookup
is already built and saved as `dld_rents_baseline_area_v1` (172 areas, overall median 52.27 AED/m²/month).

**Hypothesis.** A gradient-boosted model using area, property type, bedrooms, size, New/Renew status and
contract year will reduce MAPE by at least 20% compared with the area-median baseline, where relative
improvement = (MAPE_baseline − MAPE_model) / MAPE_baseline. Both models are trained on contracts starting
2010–2021 and tested on 2022–2023, on the same cleaned rows. MAE in AED per month is a secondary metric.
**Secondary question:** do contract-timing features (year and month) reduce MAPE beyond location, type and size?

**Refinements since Phase 0**, recorded here for approval (no change to topic, dataset or hypothesis):

| Phase 0 said | Phase 1 does | Why |
|---|---|---|
| Keep about 10 of 28 columns | Bronze keeps **16** | The cleaning rules need `contract_end_date` (duration) and `line_number` (choosing between duplicate rows); `tenant_type`, `is_free_hold`, `area_id` and `contract_amount` are kept for EDA. The CSV has no Arabic columns, so none were dropped for that reason. |
| Upload the CSV to cloud storage once | Original in `raw/`, plus a hash-checked **landing copy** in `processed/` | Unity Catalog in our workspace has external locations only for `processed` and `curated`, so Databricks cannot read `raw`. The copy has the same SHA-256 as the original. |
| Not specified | `plausible_row` flag on 32,406 rows (0.91%) | EDA found impossible values that pass the Phase-0 rules (e.g. a 77 m² flat at 3.3 billion AED a year, sizes of 930 million m²). They are kept in the data, flagged, and left out of the baseline lookup; Phase 2 reports MAPE with and without them. |

---

## Dataset and architecture

| Item | Value |
|---|---|
| Source | [Dubai Real Estates 1969–2023 (Kaggle mirror of DLD open data)](https://www.kaggle.com/datasets/zainabhejairi/dubai-real-estates-1969-2023), file `DLD_Rents.csv` only |
| Size | 1,405,747,509 bytes (1.41 GB uncompressed, 162 MB zipped), **6,585,210 rows**, 28 columns |
| Format | CSV, UTF-8, header row, dates as `dd-MM-yyyy` |
| Identity | SHA-256 `253b1de0bcc2017f8dc76e47c58cc9831510be302ffdf6129dcc566392519574` ([manifest](ingestion/manifest.json)) |
| Ingestion mode | Batch, one-time snapshot (Kaggle API → VM → AzCopy) |
| Refresh strategy | Static snapshot. A new source release would be ingested as `v2`; `v1` is never overwritten. |
| Versions | Raw `v1`; gold Delta versions 20 (run 1) and 41 (run 2); features `v1`; baseline lookup `v1` |

**Storage layout** (storage account `amazonlake60306080`, ADLS Gen2):

| Container / path | Contents | Written by |
|---|---|---|
| `raw/dld_rents/v1/` | `DLD_Rents.csv` (original, write-once) + `_manifest.json` | `ingestion/ingest.sh` |
| `processed/dld_rents/landing/v1/` | Same CSV, SHA-256 checked | `ingestion/land_for_databricks.sh` |
| `processed/dld_rents/tests/` | `bad_dates_test.csv`, the controlled-failure input | uploaded from `databricks/tests/` |
| `processed/dld_rents/runs/run_id=<id>/` | `bronze` (Parquet), `silver` (Delta), `rejects` (Parquet by reason) | `01_clean` |
| `curated/dld_rents/quality/run_id=<id>/` | `clean.json`, `gate.json`, `success.json`, `comparison.json` | job tasks |
| `curated/dld_rents/gold/` | Published table `dld_rents_gold` (Delta) | `03_publish` |
| `curated/dld_rents/features/v1/`, `baseline_area/v1/` | Feature table and baseline lookup (Delta) | `05_features` |
| `curated/dld_rents/eda/` | EDA summary JSON | `04_eda` |

Evidence: [raw folder](docs/evidence/raw_v1_folder.png) · [SHA-256 in blob metadata](docs/evidence/raw_blob_sha256_metadata.png).

**Schema, keys, assumptions and lineage:** [docs/catalog.md](docs/catalog.md). The gold table's primary key is
`contract_id`; every column also carries a description in Unity Catalog ([catalog screenshot](docs/evidence/catalog_gold.png)).

**Architecture** (Azure services and their roles):

```mermaid
flowchart TB
    K["Kaggle: DLD_Rents.csv (1.41 GB)"]

    subgraph ING["1. Ingestion: Azure VM vm-titanic-lab2"]
        VM["ingest.sh + land_for_databricks.sh<br/>download, SHA-256 manifest, AzCopy"]
    end

    subgraph LAKE["2. Storage: ADLS Gen2 amazonlake60306080"]
        RAW["raw/dld_rents/v1<br/>preserved original (write-once)"]
        LAND["processed/landing/v1<br/>same file, hash-checked"]
    end

    subgraph DBX["3. ETL: Azure Databricks job dld-rents-pipeline-60306080"]
        JOB["01_clean<br/>bronze, silver, rejects"] --> VAL["02_validate<br/>quality gate (FAIL stops publish)"]
        VAL --> PUB["03_publish<br/>gold + column comments"]
    end

    subgraph UCAT["4. Catalog: Unity Catalog dsai3202_databricks.s_60306080"]
        GOLD["dld_rents_gold<br/>3,569,746 rows"]
        FEAT["dld_rents_features_v1<br/>dld_rents_baseline_area_v1"]
    end

    K --> VM
    VM --> RAW
    VM --> LAND
    LAND --> JOB
    PUB --> GOLD
    GOLD -->|04_eda, 05_features| FEAT
```

| Service | Role |
|---|---|
| Azure VM (`vm-titanic-lab2`) | Downloads from Kaggle, computes the hash and manifest, uploads with AzCopy |
| ADLS Gen2 (`amazonlake60306080`) | Raw, processed and curated storage |
| Azure Databricks (job `dld-rents-pipeline-60306080`, cluster `dsai3202-project-60306080`) | ETL, quality gate, publishing, EDA and features |
| Unity Catalog (`dsai3202_databricks.s_60306080`) | Registers `dld_rents_gold`, `dld_rents_features_v1`, `dld_rents_baseline_area_v1` |
| GitHub | Code, configuration, evidence |

---

## Run the pipeline

**Prerequisites and permissions**
- Access to resource group `rg-dsai3202-mohamad-60306080` and **Storage Blob Data Contributor** on the lake.
- Databricks workspace with Unity Catalog external locations on `processed` and `curated`, and
  **CREATE EXTERNAL TABLE** on the curated location (granted by the instructor, as in Lab 6).
- A Kaggle account and API token.

**Dependencies**
- VM (Ubuntu 24.04): Azure CLI, AzCopy v10, Python 3, `kaggle` CLI ([requirements.txt](requirements.txt)).
- Databricks: an all-purpose cluster from policy `dsai3202-lab5` (Unity Catalog, 4.5 DBU/h). PySpark, Delta,
  pandas and matplotlib come with the Databricks runtime; nothing else is installed. The cluster settings
  (runtime version, node type, policy) are exported in [databricks/cluster.json](databricks/cluster.json); the
  tasks and parameters in [databricks/job.json](databricks/job.json) ([screenshot](docs/evidence/job_config.png)).

**Configuration.** Resource names are in [config/project.env.example](config/project.env.example). Scripts take
the lake name from `LAKE`; notebooks take it from the job parameters below. No secrets are stored in the
repository: Azure access uses `az login`, and the Kaggle token stays in `~/.kaggle/` on the VM.

**1. Ingest (on the VM)**
```bash
pip install --user --break-system-packages kaggle      # Ubuntu 24.04 blocks plain pip
mkdir -p ~/.kaggle && echo "<KAGGLE_API_TOKEN>" > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
az login
git clone <this repo> && cd dubai-rent-pipeline
LAKE=amazonlake60306080 bash ingestion/ingest.sh                 # first run: UPLOADED; any rerun: SKIPPED
LAKE=amazonlake60306080 bash ingestion/land_for_databricks.sh   # landing copy, hash-checked
```
Upload `databricks/tests/bad_dates_test.csv` to `processed/dld_rents/tests/` (portal or AzCopy).

**2. Create the job (Databricks)**
1. Import `databricks/00_common.py`, `01_clean.py`, `02_validate.py`, `03_publish.py` into one workspace folder.
2. Create a job with three notebook tasks, `clean` → `validate` → `publish`, each *Run if: All succeeded*,
   no retries, max concurrent runs 1 (or import [databricks/job.json](databricks/job.json)).
3. Job parameters:

| Key | Value |
|---|---|
| `lake` | `amazonlake60306080` |
| `catalog` | `dsai3202_databricks` |
| `schema` | `s_60306080` |
| `run_id` | `{{job.run_id}}` |
| `input_path` | `processed/dld_rents/landing/v1/DLD_Rents.csv` |
| `compare_to` | empty |
| `max_reject_share` | `0.80` |

**3. Run**
- Successful run: **Run now**.
- Safe rerun: **Run now with different parameters**, `compare_to` = an earlier successful run ID.
- Controlled failure: **Run now with different parameters**, `input_path` = `processed/dld_rents/tests/bad_dates_test.csv`.
- Always start a fresh run (never *Repair run*): each run writes to its own `run_id` folder and refuses to reuse one.

**4. EDA and features (run by hand after a successful publish)**
Import and *Run all* `eda/04_eda.py`, then `features/05_features.py`. The features notebook refuses to
overwrite `v1`; set `VERSION = "v2"` for a new version.

---

## Results and features

### Pipeline runs

| Run | Job run ID | Duration | Result | Evidence |
|---|---|---|---|---|
| 1, success | 1037737501698627 | 2 min 54 s | All tasks succeeded; gold published (Delta version 20) | [clean](docs/evidence/runs/run1_1037737501698627/clean.json) · [gate](docs/evidence/runs/run1_1037737501698627/gate.json) · [success](docs/evidence/runs/run1_1037737501698627/success.json) · [graph](docs/evidence/run1_graph.png) |
| 2, safe rerun | 950733792217660 | 2 min 41 s | `SAME CONTENT as run 1037737501698627`; gold replaced, still 3,569,746 rows (version 41) | [comparison](docs/evidence/runs/run2_950733792217660/comparison.json) · [success](docs/evidence/runs/run2_950733792217660/success.json) · [screenshot](docs/evidence/run2_rerun_sucessful_.png) |
| 3, controlled failure | 339426482912624 | 1 min 5 s | `validate` failed on `reject_share_max` (0.86 > 0.80); `publish` skipped | [gate](docs/evidence/runs/run3_339426482912624/gate.json) · [graph](docs/evidence/run3_graph.png) · [gold unchanged](docs/evidence/run3_gold_unchanged.png) |

**Ingestion rerun check.** The first `ingest.sh` run uploaded the file ([output](docs/evidence/ingest_run1_upload.txt));
the next two reported `SKIPPED` with the same etag `0x8DF42842F21B23C` and lastModified time
([output](docs/evidence/ingest_run2_3_skipped.txt), [log](ingestion/ingest_runs.log)). The preserved source was
neither duplicated nor overwritten.

### Row accounting (run 1)

6,585,210 input = **3,569,746 accepted** + **3,015,464 rejected** (balanced). The CSV is read as text and
converted with safe casts (`try_cast`, `try_to_timestamp`), so a value that cannot be read becomes null and is
rejected with a reason instead of stopping the job (0 such rows in run 1). Missing values and duplicates are
handled by the rules below. Each rejected row keeps only its first failed rule:

| Reason (Phase-0 rule) | Rows |
|---|---|
| Not residential | 1,697,614 |
| Labour camp, labour-camp room or portacabin | 489,749 |
| Size missing or ≤ 10 m² | 363,519 |
| Not a one-year contract (330–400 days) | 300,672 |
| Duplicate `contract_id` | 145,261 |
| Start year outside 2010–2023 | 15,887 |
| Annual rent below 5,000 AED | 1,496 |
| Missing area, type, sub-type or New/Renew | 1,266 |

Accepted rows: train 2010–2021 **2,646,969**, test 2022–2023 **922,777**. Counts differ from the Phase-0 scan
(e.g. 145,261 duplicates vs 1.02M rows sharing an id) only because each row is counted under its first failed
rule: many duplicate or tiny-size rows were already removed as non-residential. The labour-camp rule was
checked: every excluded row is a labour camp, labour-camp room or portacabin.

### Quality gate (`02_validate`)

| Rule | Policy | Run 1 |
|---|---|---|
| Expected columns present | FAIL | pass |
| At least one accepted row | FAIL | pass |
| Accounting balanced | FAIL | pass |
| `contract_id` unique | FAIL | pass |
| Model fields not missing | FAIL | pass |
| Phase-0 rules hold on every row | FAIL | pass |
| Reject share ≤ 0.80 (a jump signals a source format change) | FAIL | 0.458, pass |
| Every year 2010–2023 present (needed for the time split) | FAIL | pass |
| Any year under 10,000 rows | WARN | 2010 (5,689 rows) |
| Monthly rent over 1M AED | WARN | 81 rows |

Any FAIL stops the job before `03_publish`, so the published table keeps its last good version (shown by run 3).

**Independent check.** On a real 7,679-row extract of the source (the first rows of the file, exported by the
team; 96% from 2018–2019, so not representative of years), the Spark cleaning and a separate pandas
recompute of the same rules accepted the identical 4,909 contracts with the same count for every reason.
This extract was used only to verify the code; all EDA and features use the full table.

### EDA findings (all 3,569,746 rows, no sample)

Full notebook export: [eda/04_eda.html](eda/04_eda.html). Population: 3,569,746 contracts in 179 areas;
train 2,646,969 and test 922,777 (25.8%); per year from 5,689 (2010) to 468,163 (2023). Property types:
Flat 3,149,194, Villa 327,213, Studio 50,269, Complex Villas 40,260, others 2,810.

| Finding | Effect on modelling |
|---|---|
| Median rent 4,750 AED/month (p1 1,504, p99 24,840); skewness 1,565 → 0.62 after log | Train on log rent, as planned |
| Median rent per m² ranges 17.5–122.2 AED across areas with ≥ 500 contracts | Area is the strongest feature; it is also the baseline's input |
| Rent per m² peaked in 2016 (62.5), fell to 42.0 in 2021, rose to 50.9 in 2023 | Test years sit above the last training years; tree models may under-predict (Phase-0 risk confirmed) |
| log(size) vs log(rent) correlation 0.62; 0.00 on the raw scale | Use log size; raw values are distorted by outliers |
| Rent rises with bedrooms up to about 6; 28 sub-type labels | Bedrooms parsed as a numeric feature |
| New 4,583 vs Renew 4,833 AED median | Small effect; kept as a feature |
| Each year keeps 47–57% of rows; train and test lose a similar share | Cleaning did not change the population between periods |
| Only 51 test rows are in areas unseen in training, 267 in thin areas (0.03%) | The baseline fallback barely matters |
| 32,406 rows (0.91%) break a plain-sense limit: rent > 1M AED/month (81), size > 2,000 m² (29,402), rent per m² < 1 (12,215) or > 1,000 AED (2,955) | Flagged as `plausible_row = false`; identical huge sizes repeat across contracts, suggesting a plot or project area was entered |

### Features (`dld_rents_features_v1`)

Definitions, types, sources, availability and leakage notes: [features/features_spec.yaml](features/features_spec.yaml).
Notebook export: [features/05_features.html](features/05_features.html).

| Feature | Type | Source | Known at prediction time |
|---|---|---|---|
| `area_name_en` | categorical (179 areas) | `area_name_en` | yes |
| `property_type_group` | Flat / Villa / Other | `ejari_property_type_en` | yes |
| `bedrooms` | int (Studio = 0; null for 3,647 rows with non-bedroom labels) | `ejari_property_sub_type_en` | yes |
| `sub_type_group` | categorical (labels with < 1,000 rows → other) | `ejari_property_sub_type_en` | yes |
| `size_m2`, `log_size_m2` | double | `actual_area` | yes |
| `reg_type` | New / Renew | `contract_reg_type_en` | yes |
| `contract_year` | int | `contract_start_date` | yes |
| `contract_month` | int (secondary question only) | `contract_start_date` | yes |

Target `log_monthly_rent`; MAPE and MAE are computed on `monthly_rent_aed`. No feature selection is applied.

**Leakage risks and checks** (all passed in the notebook):
- Each contract is one row, so no contract is in both train and test.
- Every train row is 2010–2021 and every test row 2022–2023.
- No feature is the rent, the contract amount, the end date or the duration.
- The baseline lookup uses training years only (latest year in it: 2021) and plausible rows only.
- `plausible_row` is computed from rent, so it is an evaluation filter, never a model input.
- `contract_year` cannot extrapolate beyond 2021 in tree models; reported as a risk, not leakage.

### Limitations

- `01_clean` reads its rejects folder back for row accounting; an input with zero rejected rows would leave
  that folder empty and stop the task. It does not affect this dataset.
- The 32,406 implausible rows are flagged, not removed, because Phase 0 defines no rule for them.
- Gold keeps two Delta versions (146 MB); `VACUUM` is deliberately not run so earlier versions stay restorable.

---

## Phase 1 resource use, contributions and reused code

**Measured choice: reduce early to Parquet.** The first job step converts the CSV to Parquet with the 16 needed
columns; every later step reads the Parquet.

| Measure | CSV | Bronze Parquet | Change |
|---|---|---|---|
| Size in the lake | 1,405.7 MB | 118.6 MB | 11.9× smaller |
| Same query (contracts per area) | 9.4 s | 1.0 s | 9.5× faster |

The conversion takes 18.6 s per run and pays for itself after about two queries.

**Compute.** Cluster `dsai3202-project-60306080` at 4.5 DBU/h. The three runs took 6 min 40 s in total
(≈ 0.50 DBU): run 1 0.22, run 2 0.20, run 3 0.08. The failed run is the cheapest because the gate stops it
before publishing. Costs are reported in DBU because the course DBU price is not published to us.

**Cleanup.**
1. Terminate the Databricks cluster after use (it bills while idle until its 60-minute auto-termination).
2. Stop the VM so it shows *Stopped (deallocated)*; it is needed only for ingestion.
3. Keep the lake data, tables and job until grading; do not run `VACUUM` or delete run folders.
4. After grading: delete `processed/dld_rents/runs/`, the landing copy, and the three Unity Catalog tables if storage must be freed.

**Contributions**
- **Mohamad Zain:** Azure setup, ingestion scripts and manifest, Databricks job and the three runs, registration, running the EDA and features notebooks, cost measurement, cleanup.
- **Muzayyan Parkar:** README, catalog documentation and diagrams, running the EDA and features notebooks, interpretation of the EDA findings, feature and leakage write-up, review of the evidence.

**Reused code and adaptations**

| Source | Reused | Changed for this project |
|---|---|---|
| Lab 3 (ingestion) | Source receipt with SHA-256, write-once upload, rerun check | Kaggle API source, single CSV, versioned `raw/dld_rents/v1/`, hash in blob metadata, STOP on a different hash, landing copy for Unity Catalog |
| Lab 5 (bronze to silver) | Per-run folders, rejects with a reason, balanced accounting | Dubai Ejari columns and the Phase-0 rules; safe casts; deterministic duplicate winner |
| Lab 6 (quality gate and publish) | 3-task job, `{{job.run_id}}`, `mode("error")`, FAIL/WARN rules, `gate.json`/`success.json`, `exceptAll` comparison, table registration, compare-before-replace | Rules for this dataset (reject share, year coverage), content fingerprint, rent target and time split, column comments |
| Lab 7 (features) | Versioned feature output, spec with source/type/availability, leakage review | Phase-0 features, bedroom parsing, baseline lookup from training years, Delta table instead of a managed feature store |

---

# Phase 2: modeling, validation and deployment

Phase 2 trains a model on the Phase-1 feature table, checks it against the area-median baseline on the
untouched 2022–2023 contracts, registers it with its lineage, and serves it from a managed online endpoint
(Lab 10 pattern). Everything runs in the Azure ML workspace `mlwdsai320260306080` (resource group
`rg-dsai3202-mohamad-60306080`, Qatar Central). All code is in [`aml/`](aml); all evidence is in
[`docs/evidence/phase2/`](docs/evidence/phase2).

**Result.** The hypothesis is **supported**. On 917,112 plausible 2022–2023 contracts, the model's MAPE is
**0.169** against the baseline's **0.444**, a **61.9%** relative improvement (required: 20%). Judged on median
absolute percentage error instead (12.7% vs 20.2%), the improvement is still **37%**. The model under-predicts
the later years: median prediction/true rent is 0.94 in 2022 and 0.85 in 2023.

| Stage | What happened | Azure artifact | Evidence |
|---|---|---|---|
| 0. Hand-off | Phase-1 tables exported once from Databricks, frozen in a hash-named folder, registered | data asset `dubai-rents-features:1` | [export_report](docs/evidence/phase2/export_report.json) · [data_snapshot](docs/evidence/phase2/data_snapshot.json) · [data_asset](docs/evidence/phase2/data_asset.json) |
| 1–2. Validate | 3 settings compared on 2021; secondary question answered | job `clever_vinegar_fjf68w8wqz` (commit `9da70a2`) | [validate/](docs/evidence/phase2/validate) |
| 3. Holdout | chosen setting trained on 2010–2021, scored once on 2022–2023 | job `modest_okra_2l7l8070k6` (commit `c82be2d`) | [final/](docs/evidence/phase2/final) |
| 4. Register | model registered with commit, run, data, metrics and limitations | model `dubai-rent-model:1` | [model-v1.yml](aml/model-v1.yml) · [load_check](docs/evidence/phase2/registry/load_check.json) |
| 5. Deploy | managed online endpoint, one deployment | `ep-dubairent-60306080` / `blue` | [endpoint](docs/evidence/phase2/deploy/endpoint.json) · [deployment](docs/evidence/phase2/deploy/deployment_blue.json) · [details](docs/evidence/phase2/deploy/endpoint_details.png) · [test](docs/evidence/phase2/deploy/endpoint_test.png) |
| 6. Verify | functional, offline-vs-deployed and latency checks; endpoint deleted | — | [deploy/](docs/evidence/phase2/deploy) |

```mermaid
flowchart LR
    F["Unity Catalog<br/>dld_rents_features_v1 (Delta v7)<br/>dld_rents_baseline_area_v1 (Delta v1)"]
    F -->|06_export_for_aml| E["curated/dld_rents/aml_export/v1<br/>plain Parquet + _export.json"]
    E -->|retain_for_aml.py| S["curated/dld_rents/aml_snapshots/525948929580…<br/>hash-named, write-once"]
    S --> D["Data asset<br/>dubai-rents-features:1"]
    D --> V["Job: validate<br/>train 2010–2020, score 2021"]
    D --> T["Job: final<br/>train 2010–2021, score 2022–2023 once"]
    V -->|chosen.json: large| T
    T -->|model_yml.py| M["Registry<br/>dubai-rent-model:1"]
    M --> EP["Endpoint ep-dubairent-60306080<br/>deployment blue, 1 × DS2_v2"]
    C["Caller: raw contract record (JSON)"] -->|HTTPS + key| EP
```

---

## Model and evaluation

### Data used for training

The Azure ML jobs read the retained snapshot `dubai-rents-features:1`, never a live path. It holds the full
Phase-1 feature table (3,569,746 contracts, Delta version 7) and the baseline lookup (172 areas, Delta
version 1), exported once by [databricks/06_export_for_aml.py](databricks/06_export_for_aml.py) and frozen by
[aml/retain_for_aml.py](aml/retain_for_aml.py) (adapted from Lab 8 `retain_data.py`). The folder is named after
the SHA-256 of its manifest (`525948929580fa75…db93a`); every job re-hashes the files with
[aml/snapshot.py](aml/snapshot.py) (Lab 8 `snapshot_fingerprint`) and stops if one byte changed. Both job logs
start with `snapshot verified: 525948929580…`. **No sampling**: every job uses all rows of its split.

### Splits (time-based, from the immutable `split` column)

| Use | Rows | Rule |
|---|---|---|
| Model choice: train | 2,229,420 | `split = 'train'`, contract years 2010–2020, `plausible_row` |
| Model choice: validation | 393,641 | `split = 'train'`, contract year 2021 (all rows; MAPE reported on plausible rows) |
| Final fit | 2,620,228 | `split = 'train'` (2010–2021), `plausible_row` |
| Holdout (touched once) | 922,777 (917,112 plausible) | `split = 'test'` (2022–2023) |

Time order matches the intended use: the model prices contracts that start after the data it learned from.
Exact membership is pinned by the SHA-256 of each split's sorted `contract_id` list, logged with each run
([validate splits](docs/evidence/phase2/validate/splits.json), [final splits](docs/evidence/phase2/final/splits.json);
holdout `d1692730dfbb…`). The 32,406 rows flagged in Phase 1 as data-entry errors (`plausible_row = false`,
e.g. 930 million m²) are left out of training.

**Primary rows for the verdict: plausible rows**, decided in code (`PRIMARY_ROWS` in
[aml/train.py](aml/train.py)) before the holdout was scored, as Phase 1 announced ("Phase 2 reports MAPE with
and without them"). All-rows results are reported next to them. On all rows, a handful of impossible sizes
make the baseline's MAPE meaningless (118 on validation, 52.5 on the holdout), so a 20% test there would say
nothing about the model.

### Baseline

The Phase-0 rule: **predicted rent = size (m²) × the area's median monthly rent per m²**, with the overall
median for unseen areas.
- Validation: the lookup is recomputed inside the job from the 2010–2020 plausible rows, so 2021 rents never enter it.
- Holdout: the Phase-1 lookup `dld_rents_baseline_area_v1` (2010–2021 plausible rows, 172 areas, fallback 52.27 AED/m²/month), read from the same snapshot.

### Candidate model and why

`HistGradientBoostingRegressor` (scikit-learn 1.5.2), trained on `log(monthly rent)` and returning AED through
`TransformedTargetRegressor`.
- **Categorical inputs handled natively.** Area (172 trained values) is below the 255-category limit, so area, property type, sub-type and New/Renew enter as categories with no one-hot explosion.
- **Interactions without hand-made features.** Rent per m² depends on area × type × size; boosted trees learn these combinations.
- **Missing bedrooms** (non-bedroom labels) are handled by the trees' missing-value branch.
- **Log target** matches the EDA (skewness 1,565 → 0.62) and makes errors relative, which is what MAPE measures.
- **Fast enough** for 2.6 M rows on serverless compute (100 s per fit) and for single-record serving (12.5 ms model compute at p95).

**Features** ([features_spec.yaml](features/features_spec.yaml) v1, main model): `area_name_en`,
`property_type_group`, `bedrooms`, `sub_type_group`, `size_m2`, `log_size_m2`, `reg_type`, `contract_year`.
`contract_month` is used only for the secondary question.

**Preprocessing fitted on training rows only.** The `OrdinalEncoder` for the four text columns, the trees'
bins and the target transform are all fitted inside one scikit-learn pipeline on the training rows, and saved
inside the registered model. The feature rules (type group, bedrooms from the sub-type label) are one shared
module, [aml/dubai_features.py](aml/dubai_features.py), used by training, the endpoint and the checks.

**Reproducibility.** Seed 42 (model and early-stopping split); environment `sentiment-env:1` (Python 3.11.9,
scikit-learn 1.5.2, pandas 2.2.3, MLflow 2.17.2; the full package list is logged as
[environment.json](docs/evidence/phase2/final/environment.json)); every run logs its data hash, split
membership hashes, settings and the git commit, passed in by [aml/submit.sh](aml/submit.sh), which refuses to
submit uncommitted code.

### Model choice on validation (2021)

Job `clever_vinegar_fjf68w8wqz`, commit `9da70a2` ([leaderboard](docs/evidence/phase2/validate/leaderboard.json),
[log](docs/evidence/phase2/validate/std_log.txt)). Validation MAPE on plausible 2021 rows:

| Run | Settings | Val MAPE | Val MAE (AED/month) | Train MAPE | Rounds |
|---|---|---|---|---|---|
| Baseline | area median × size (2010–2020) | 0.576 | — | — | — |
| small | 31 leaves, min 20 per leaf | 0.176 | 898 | 0.125 | 500 |
| medium | 127 leaves, min 50 per leaf | 0.169 | 854 | 0.113 | 800 |
| **large (chosen)** | 255 leaves, min 100 per leaf, L2 1.0 | **0.167** | **845** | 0.110 | 1000 |
| large, no timing | without `contract_year` | 0.331 | 1,390 | 0.161 | 1000 |
| large, + month | with `contract_month` | 0.177 | 886 | 0.102 | 1000 |

**Choice:** `large`, the lowest validation MAPE of the three settings with the main features
([chosen.json](docs/evidence/phase2/validate/chosen.json)). The test rows were not read into any frame the
validate job used.

**Secondary question** (do timing features help beyond location, type and size?): **the year does, the month
does not.** Removing `contract_year` doubles validation MAPE (0.167 → 0.331), because the rent level moves from
year to year; adding `contract_month` makes it slightly worse (0.177).

### Holdout result (2022–2023, scored once)

Job `modest_okra_2l7l8070k6`, commit `c82be2d` ([holdout.json](docs/evidence/phase2/final/holdout.json),
[log](docs/evidence/phase2/final/std_log.txt)).

| Plausible rows (917,112) | Model | Baseline |
|---|---|---|
| **MAPE** (primary) | **0.169** | **0.444** |
| MAE (AED/month) | 1,234 | 2,437 |
| Median absolute % error | 12.7% | 20.2% |
| Within 10% of the true rent | 41.1% | 25.7% |
| Within 20% of the true rent | 69.0% | 49.5% |
| Median prediction / true rent | 0.90 | 1.06 |

| All rows (922,777) | Model | Baseline |
|---|---|---|
| MAPE | 0.170 | 52.5 |
| MAE (AED/month) | 1,649 | 223,466 |

**Verdict: supported.** Relative improvement on plausible rows = (0.444 − 0.169) / 0.444 = **61.9%**, above the
20% threshold. Because the baseline's mean error is pulled up by a long tail of large misses (its mean APE
0.444 vs median 0.202), we also report the improvement in median APE: (20.2 − 12.7) / 20.2 = **37%**, still
above 20%. The secondary metric agrees: MAE falls from 2,437 to 1,234 AED per month.

### Error analysis

Full slices: [slices.json](docs/evidence/phase2/final/slices.json) (by year, property type, New/Renew,
bedrooms, size band, seen/unseen area, the 10 largest areas and the 10 worst areas with ≥ 1,000 rows).
Representative errors at the 10th, 50th, 90th and 99th percentile and the five largest:
[examples.json](docs/evidence/phase2/final/examples.json).

| Slice | Rows | Model MAPE | Baseline MAPE | Median pred / true |
|---|---|---|---|---|
| Year 2022 | 451,688 | 0.139 | 0.469 | 0.94 |
| **Year 2023** | 465,424 | **0.199** | 0.420 | **0.85** |
| Flat | 829,954 | 0.166 | 0.436 | 0.90 |
| Villa | 86,621 | 0.200 | 0.521 | 0.88 |
| Other | 537 | 0.199 | 0.866 | 0.94 |

**The relevant error slice is time.** The model under-predicts, and more so the further the contract is from
the training years: 6% low in 2022, 15% low in 2023, and MAPE rises from 0.139 to 0.199. This is the risk named
in Phase 0 and confirmed by the EDA (rent per m² fell to 42.0 in 2021 and rose to 50.9 in 2023): trees cannot
extrapolate `contract_year`, so 2022–2023 contracts are priced at the 2021 level. Villas are harder than flats
(0.200 vs 0.166), with fewer rows and more varied sizes.

### Limitations

- **Rent level drifts after 2021.** Predictions for later years are systematically low; a deployed model would need retraining on recent contracts, or a separate rent-index adjustment.
- **Judged on plausible rows.** Data-entry rows are excluded from training and from the primary metric; the endpoint rejects sizes above 2,000 m² for the same reason.
- **Three settings, chosen on one validation year.** Early stopping did not trigger (every setting used all its rounds), so the models may improve slightly with more rounds; the gap between settings was 0.009 MAPE.
- **Unseen areas and labels** go to the model's missing-category branch, so the prediction carries no area information; the endpoint warns when this happens.
- **Spelling of real labels.** The data's one-bedroom label is `1bed room+Hall` (the others are `N bed rooms+hall`), not the `N bed rooms+hall` pattern written in `features_spec.yaml` v1. The rule parsed it correctly (bedrooms = 1); the endpoint contract lists the exact labels.

---

## Traceability and deployment

### Lineage of the deployed model

| Link | Identifier |
|---|---|
| Source file | `DLD_Rents.csv`, SHA-256 `253b1de0…19574` ([manifest](ingestion/manifest.json)) |
| Feature table | `dld_rents_features_v1`, Delta version 7, built from `dld_rents_gold` |
| Baseline lookup | `dld_rents_baseline_area_v1`, Delta version 1 |
| Retained snapshot | `curated/dld_rents/aml_snapshots/525948929580fa75195cb597d0837c283fa44fb0d20f920b396feb0d811db93a/` |
| Data asset | `dubai-rents-features:1` (points at the snapshot folder, not at a folder that can be replaced) |
| Training environment | `sentiment-env:1` |
| Validation run | `clever_vinegar_fjf68w8wqz`, commit `9da70a2` |
| Training run | `modest_okra_2l7l8070k6`, commit `c82be2d`, setting `large`, seed 42 |
| Registered model | **`dubai-rent-model:1`** (MLflow model: fitted encoder, trees and target transform in one object) |
| Serving environment | `dubai-rent-inference-env:1` |
| Deployed | endpoint `ep-dubairent-60306080`, deployment `blue`, model `dubai-rent-model:1`, 100% traffic |

The model's tags are written by [aml/model_yml.py](aml/model_yml.py) (adapted from Lab 9) from the job and its
evidence, never typed by hand: `git_commit`, `training_job`, `validate_job`, `data_asset`, `data_sha256`,
`feature_version`, Delta versions, split membership hashes, `hyperparameters`, `features`, `preprocessing`,
holdout and validation metrics, `hypothesis_supported` and `limitations`
([model-v1.yml](aml/model-v1.yml)). The script stops if the job's data hash differs from the snapshot or its
setting differs from `chosen.json`.

**Registered = evaluated.** [aml/load_model.py](aml/load_model.py) (adapted from Lab 9) loads
`dubai-rent-model:1` in a fresh process by name and version only, re-predicts the 200 fixed holdout rows the
final job saved, and finds a largest relative difference of **0.0** from the predictions that job evaluated
([load_check.json](docs/evidence/phase2/registry/load_check.json)).

### Input contract

The endpoint accepts **raw contract records**, not computed features. The serving code computes the features
with the same module training used ([aml/dubai_features.py](aml/dubai_features.py)).

**Request:** `POST` JSON `{"data": [record, ...]}`, at most 1,000 records. Header `Authorization: Bearer <key>`.

| Field | Type | Accepted values |
|---|---|---|
| `id` | any (optional) | returned in `ids` so answers can be matched to records |
| `area_name_en` | text | official DLD area name, e.g. `Al Barsha South Fourth` (172 trained areas) |
| `property_type` | text | Ejari property type, e.g. `Flat`, `Villa`, `Studio` (grouped as Flat / Villa / Other) |
| `property_sub_type` | text | `Studio`, `1bed room+Hall`, `2 bed rooms+hall` … `7 bed rooms+hall`, `Duplex`; other labels are scored as `other` |
| `size_m2` | number | above 10 and at most 2,000 |
| `reg_type` | text | `New` or `Renew` |
| `contract_start_date` | text | `YYYY-MM-DD`, years 2010–2030 |

**Response:** `{"predictions": [3477.2, ...], "unit": "AED per month", "model": "dubai-rent-model:1", "n": 1}`,
plus `ids` when records carry an id, `normalised` (spelling changes made, per record) and `warnings`
(per record: area or sub-type not seen in training, contract year after 2023).

**Spelling.** Labels are matched ignoring case and spaces, and sub-types also by bedroom count, so
`1 Bed Rooms + Hall` becomes `1bed room+Hall` and gives exactly the same prediction (functional test
`valid_spelling_variant`). Exact labels pass through unchanged.

**Errors.** `score.py` checks each request in order (body present → JSON → shape and ≤ 1,000 records → all
fields present → types and ranges) and, on the first failure, answers with `{"error": "...", "expected_fields":
{...}, "accepted_property_sub_type": [...], ...}` and no predictions. As in Lab 10, the error comes back with
HTTP 200 and an `error` key rather than a crash (HTTP 424). An exception inside the model raises and appears in
the deployment log.

**Feature computation, for callers who want it offline:** `canonicalise()` then `raw_to_features()` then
`prepare()` in [aml/dubai_features.py](aml/dubai_features.py), with the model's own column list
`model_features(model)`.

### Deployment configuration

| File | Role |
|---|---|
| [aml/endpoint.yml](aml/endpoint.yml) | endpoint `ep-dubairent-60306080`, key authentication |
| [aml/deployment.yml](aml/deployment.yml) | deployment `blue`: `azureml:dubai-rent-model:1` (exact version), code `aml/`, `score.py`, `dubai-rent-inference-env:1`, 1 × `Standard_DS2_v2`, 10 s request timeout |
| [aml/inference-env.yml](aml/inference-env.yml), [inference-conda.yml](aml/inference-conda.yml) | serving image: the training versions of Python, NumPy, SciPy, pandas, scikit-learn and MLflow, plus `azureml-inference-server-http` |
| [aml/score.py](aml/score.py) | `init()` loads the model once; `run()` validates, normalises spelling, computes features, predicts |
| [aml/sample-request.json](aml/sample-request.json) | two example records |

### Access, setup and redeployment

**Access.** The instructor needs Reader (or Contributor) on resource group `rg-dsai3202-mohamad-60306080`
to see the workspace, data asset, jobs, model and endpoint in ml.azure.com; repository access is given on GitHub.
The endpoint key is never stored in the repository: whoever calls the endpoint reads it from Azure.

**Reproduce Phase 2 from scratch** (VM with Azure CLI + `ml` extension, signed in with `az login`; `RG` and `WS` set):

```bash
# Stage 0a (Databricks): import and Run all databricks/06_export_for_aml.py
# Stage 0b (VM): freeze the export and register the data asset
python3 aml/retain_for_aml.py
az ml data create -f aml/data-asset.yml -g $RG -w $WS
# Stages 1-3: validation job, then the final job with the setting from chosen.json
bash aml/submit.sh aml/job-validate.yml
bash aml/submit.sh aml/job-final.yml inputs.setting=large
# Stage 4: register and check the model
python3 aml/model_yml.py
az ml model create -f aml/model-v1.yml -g $RG -w $WS
python3 aml/load_model.py
```

**Redeploy** (the model and environments stay registered after the endpoint is deleted; about 10–15 minutes):

```bash
az ml environment create -f aml/inference-env.yml -g $RG -w $WS        # only if it does not exist yet
az ml online-endpoint create -f aml/endpoint.yml -g $RG -w $WS
az ml online-deployment create -f aml/deployment.yml -g $RG -w $WS --all-traffic
az ml online-endpoint invoke -n ep-dubairent-60306080 -g $RG -w $WS --request-file aml/sample-request.json
python3 aml/check_endpoint.py all                                      # functional, same-input and latency checks
```

**Call it from any client:**

```bash
SCORING_URI=$(az ml online-endpoint show -n ep-dubairent-60306080 -g $RG -w $WS --query scoring_uri -o tsv)
KEY=$(az ml online-endpoint get-credentials -n ep-dubairent-60306080 -g $RG -w $WS --query primaryKey -o tsv)
curl -s -X POST "$SCORING_URI" -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
     --data-binary @aml/sample-request.json
```

**Availability.** The endpoint bills every hour it exists, so it is deleted between sessions and redeployed for
the D2L assessment window and for the presentation on Tuesday 1 December 2026.

---

## Verification and resource use

All three checks are run by [aml/check_endpoint.py](aml/check_endpoint.py) (adapted from Lab 10
`same_input_check.py` and `traffic_check.py`) against the live endpoint, from the VM.

### Functional checks: 13 of 13 passed

[functional_tests.json](docs/evidence/phase2/deploy/functional_tests.json) saves every input, output, HTTP
status, the deployment that answered (`blue`) and the model version (`dubai-rent-model:1`).

| Case | Result |
|---|---|
| Two real-label records with ids | predictions 3,477.20 and 21,562.79 AED/month, ids returned |
| One record with exact labels | 3,477.20 |
| Same record typed differently (`1 Bed Rooms + Hall`, lower-case area, `new`) | 3,477.20, with the changes listed in `normalised` |
| Unseen area, unseen sub-type, year 2026 | a prediction plus three `warnings` |
| Empty body; not JSON; no `data` key; 1,001 records | error, no prediction |
| Missing `size_m2`; text for `size_m2`; 930,000,000 m²; `reg_type` "Monthly"; date `01/06/2023` | error naming the field and the accepted values, no prediction |

### Offline and deployed consistency: SAME

[same_input_check.json](docs/evidence/phase2/deploy/same_input_check.json). Inputs: the 200 fixed holdout rows
the final job saved ([check_rows.json](docs/evidence/phase2/final/check_rows.json), chosen by the smallest hash
of `contract_id`), sent as raw records. Route 1: the registered model downloaded to the VM, run through the same
`score.py`. Route 2: the endpoint, in batches of 100. Answers are matched **by id**.

| Measure | Value |
|---|---|
| Rows sent / matched by id | 200 / 200 |
| Declared tolerance | 0.01 AED (both routes round to 2 decimals) |
| Largest difference, saved model vs endpoint | **0.0000 AED** |
| Largest difference, saved model vs the final job's own predictions | 0.0050 AED (the rounding) |
| Served by | `blue`, `dubai-rent-model:1` |

### Performance

**Target:** client-observed latency at p95 ≤ 1,000 ms for one record per request (the Lab 10 target).
Measured from the VM with 200 sequential single-record requests ([latency.json](docs/evidence/phase2/deploy/latency.json)):

| p50 | p95 | max | failures | throughput |
|---|---|---|---|---|
| 42.3 ms | **53.4 ms** | 151.5 ms | 0 of 200 | 22.4 requests/s |

**Target met.** The model itself takes 12.5 ms at p95 (timed inside the training job); the rest is the network,
Azure's gateway and input validation.

**Cost/performance choice: one `Standard_DS2_v2` (2 vCPU) instead of the recommended `Standard_DS3_v2`.**
Azure warns that DS2_v2 is below its recommended size. The measured p95 of 53 ms is about 19 times under the
target with zero failures, so the larger VM would add cost without a requirement it meets better. One instance
also keeps the shared class core quota free.

### Resource use

| Resource | Use | Cost |
|---|---|---|
| Validation job (serverless) | about 8 minutes; 5 fits on 2.2 M rows, 37–106 s each | serverless per-minute rate (Cost Management) |
| Final job (serverless) | about 9 minutes; one 100 s fit and the holdout evaluation | serverless per-minute rate (Cost Management) |
| Endpoint `blue` (1 × DS2_v2) | created 14:47, deleted about 15:38 on 28 Nov ([cleanup.txt](docs/evidence/phase2/deploy/cleanup.txt)) | about 51 min × $0.137/hour ≈ **$0.12** |
| Registry, environments, data asset | stored in the workspace | storage only |

### Cleanup procedure

1. After each session, delete the endpoint (it removes the `blue` VM):
   `az ml online-endpoint delete -n ep-dubairent-60306080 -g $RG -w $WS --yes`, then check that
   `az ml online-endpoint list --query "[?name=='ep-dubairent-60306080']"` returns nothing.
2. Keep `dubai-rent-model:1`, both environments, `dubai-rent-features:1` and the snapshot folder until grading:
   redeployment needs them, and the model's lineage points at them.
3. Stop the VM so it shows *Stopped (deallocated)*.
4. After grading: delete the workspace's endpoint (if redeployed), then the snapshot and export folders under
   `curated/dld_rents/` if storage must be freed.

---

## Phase 2 contributions and reused code

**Contributions**
- **Mohamad Zain:** Databricks export, snapshot and data asset, submitting and checking the validation and final jobs, model registration and load check; endpoint deployment, the three verification checks, screenshots and cleanup; evidence commits, verdicts.
- **Muzayyan Parkar:** Model registration and load check, checking the validation and final jobs, endpoint creation and deployment, README.md, slides, error analysis, verdicts.

**Reused code and adaptations**

| Source | Reused | Changed for this project |
|---|---|---|
| Lab 8 (`retain_data.py`, `ml_contract.py`, `job.yml`, `conda.yml`) | content-addressed snapshot, `snapshot_fingerprint`, command job on serverless compute, `sentiment-env:1` | snapshot of a Databricks Delta export with two tables; provenance with Delta versions; regression job |
| Lab 9 (`train.py`, `sweep.yml`, `model_yml.py`, `load_model.py`, `evaluate_holdout.py`) | MLflow params/metrics/model, single-row latency timing, choose on validation then evaluate once, tags from the run, load by name and version | regression target (log rent, MAPE/MAE), categorical encoding in the pipeline, time split by year, area-median baseline, validation grid in one job instead of a sweep, git commit and limitations in the tags, check that the registered model reproduces the evaluated predictions |
| Lab 10 (`score.py`, `deploy/*.yml`, `same_input_check.py`, `traffic_check.py`, `lab10_common.py`) | `init()`/`run()` with numbered checks, error answers instead of crashes, serving environment, endpoint and deployment files, match-by-id consistency check, client p95 | raw records with text fields, spelling normalisation and warnings, features computed by the training module, rent output; one deployment instead of blue/green |

---

## AI use

| Tool | What we asked | What it returned | What we changed or checked |
|---|---|---|---|
| Claude (Anthropic) | Phase 1: a step-by-step plan for Phase 1 from our Phase 0, the guideline and Labs 3–7 | A staged plan and a split of the work | Chose our own split and cut optional parts (ADF, managed feature store) to fit the deadline |
| Claude | Ingestion and landing scripts | `ingest.sh`, `land_for_databricks.sh` | Ran them on our VM; reported a bug (the first run stopped after upload), which was fixed; kept the first run's output as evidence |
| Claude | Databricks clean/validate/publish notebooks | Notebooks adapted from Lab 5/6 patterns | Ran them on our job; reported two workspace errors (no access to `raw`; `errorifexists` not supported), which led to the landing copy and to aligning the code with our Lab 6 notebooks (`mode("error")`, table registration) |
| Claude | EDA and feature notebooks | Notebooks adapted from Lab 6/7 patterns | Ran them on the full table; the first EDA run showed an impossible tail quantile, so the quantile accuracy and outlier limits were corrected and the notebook re-run |
| Claude | Verification of the cleaning rules | A pandas recompute of the rules | We exported a 7,679-row extract of the source; both methods accepted the same 4,909 contracts |
| Claude | An initial README draft from our run outputs | A full draft with the required section structure, plus a gap checklist (missing AI-use section, evidence links, cost measurement) | We used the draft as a starting point. Removed or corrected results it had invented, replaced its figures with values from our own JSON/screenshots, and rewrote the cost, EDA, leakage and contributions sections from our own works |
| Claude | Phase 2: a plan from the Phase-2 guideline, Labs 8–10, Lectures 8–10 and our Phase-1 repository | A staged plan and a list of what the labs did not cover (regression metrics, categorical inputs, our time split, the Databricks to Azure ML handoff) | We decided to finish the project before Lab 10 and to run one stage at a time, checking each stage's output before the next |
| Claude | Phase 2: the Databricks export and the snapshot script | `06_export_for_aml.py`, `retain_for_aml.py` (adapted from Lab 8), tested by Claude on a local copy of the folder layout | Ran them in our Databricks workspace and on our VM: all 13 export checks passed; a rerun verified the snapshot instead of copying it.           |
|  |  |  |  |
| Claude | Phase 2: model registration and a load check | `model_yml.py`, `load_model.py` (adapted from Lab 9) | Registered the model and ran the load check; its example output showed that the real labels differ from the ones assumed (`1bed room+Hall`, official DLD area names), which led to the spelling normalisation in the endpoint and a corrected example |
| Claude | Phase 2:  deployment files and endpoint checks | endpoint/deployment/environment YAMLs, `sample-request.json`, `check_endpoint.py` (adapted from Lab 10) | Deployed the endpoint, ran all checks against it, took the screenshots in the studio and deleted the endpoint |
| Claude | Phase 2: help with tooling problems | Explanations and commands for a 32-bit PowerShell without `ssh`, a VM folder that was not a git clone, and GitHub token errors | We ran the fixes and confirmed each one worked |
|  |  |  |  |
