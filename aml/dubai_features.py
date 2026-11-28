"""dubai_features.py - the model's input columns and the raw-record -> feature rules.

One file, imported by train.py (training), score.py (the endpoint) and the checks, so the
three can never disagree about what a feature means.

The rules are a pandas copy of databricks/../features/05_features.py (Phase 1, Spark) and of
features/features_spec.yaml v1:
  property_type_group : Flat (flat, studio, penthouse, hotel apartments) / Villa (any type with "villa") / Other
  bedrooms            : Studio = 0; "N bed rooms+hall" (incl. "+Maids Room") = N; any other label = null
                        (the real 1-bedroom label is "1bed room+Hall"; the rule parses it as 1)
  sub_type_group      : the sub-type label if it is one of the frequent labels, otherwise "other"
  log_size_m2         : ln(size_m2)
  contract_year/month : from contract_start_date

canonicalise() maps what an endpoint caller typed (any case or spacing) to the exact trained labels.

The frequent sub-type labels are not typed here: the fitted model's encoder learned them from the
training rows, and frequent_sub_types(model) reads them back, so the endpoint uses exactly the
labels the model was trained on.
"""
import re

import numpy as np
import pandas as pd

CAT_FEATURES = ["area_name_en", "property_type_group", "sub_type_group", "reg_type"]
MAIN_FEATURES = ["area_name_en", "property_type_group", "bedrooms", "sub_type_group",
                 "size_m2", "log_size_m2", "reg_type", "contract_year"]        # features_spec.yaml v1
FEATURE_SETS = {
    "main":       MAIN_FEATURES,                                               # the hypothesis model
    "no_timing":  [f for f in MAIN_FEATURES if f != "contract_year"],         # secondary question
    "with_month": MAIN_FEATURES + ["contract_month"],                          # secondary question
}

# What a caller sends to the endpoint (one object per contract).
RAW_FIELDS = {
    "area_name_en": str,          # official DLD area name, e.g. "Al Barsha South Fourth" (172 trained areas)
    "property_type": str,         # Ejari property type, e.g. "Flat", "Villa", "Studio"
    "property_sub_type": str,     # Ejari sub-type label: "Studio", "1bed room+Hall", "2 bed rooms+hall" ... "7 bed rooms+hall", "Duplex"
    "size_m2": float,             # property size in square metres, > 10
    "reg_type": str,              # "New" or "Renew"
    "contract_start_date": str,   # "YYYY-MM-DD"
}
REG_TYPES = ("New", "Renew")
MIN_SIZE_M2 = 10.0                # Phase-0 cleaning rule: sizes <= 10 m2 were rejected

_BED = re.compile(r"^(\d+)\s*bed\s*rooms?\s*\+\s*hall")


def property_type_group(property_type: str) -> str:
    t = str(property_type).strip().lower()
    if t in ("flat", "studio", "penthouse", "hotel apartments"):
        return "Flat"
    if "villa" in t:
        return "Villa"
    return "Other"


def bedrooms(property_sub_type: str):
    s = str(property_sub_type).strip().lower()
    if s == "studio":
        return 0
    m = _BED.match(s)
    return int(m.group(1)) if m else None


def sub_type_group(property_sub_type: str, frequent) -> str:
    return property_sub_type if property_sub_type in frequent else "other"


def frequent_sub_types(model) -> set:
    """The sub-type labels the fitted encoder knows, without "other"."""
    reg = getattr(model, "regressor_", model)
    enc = reg.named_steps["prep"].named_transformers_["cat"]
    cats = dict(zip(enc.feature_names_in_, enc.categories_))
    return {c for c in cats["sub_type_group"] if c != "other"}


def known_areas(model) -> set:
    reg = getattr(model, "regressor_", model)
    enc = reg.named_steps["prep"].named_transformers_["cat"]
    return set(dict(zip(enc.feature_names_in_, enc.categories_))["area_name_en"])


def model_features(model) -> list:
    """The columns the fitted model expects, in order."""
    reg = getattr(model, "regressor_", model)
    return [str(c) for c in reg.feature_names_in_]


def _key(s) -> str:
    """Comparison key: lower case, no spaces. '1 Bed Room + Hall' -> '1bedroom+hall'."""
    return re.sub(r"\s+", "", str(s)).lower()


def canonicalise(raw: pd.DataFrame, model):
    """Map what a caller typed to the exact labels the model was trained on.

    Exact labels pass through unchanged, so correct input is scored exactly as in training.
      property_sub_type : exact -> same ignoring case/spaces -> same bedroom count -> left as typed
                          (it then becomes "other", with a warning)
      area_name_en      : exact -> same ignoring case/spaces -> left as typed, with a warning
                          (an unseen area has no learned effect; the model uses its missing-category branch)
      reg_type          : New / Renew in any case (score.py has already rejected other values)
    Returns (canonical frame, per-row list of changes, per-row list of warnings).
    """
    subs, areas = sorted(frequent_sub_types(model)), sorted(known_areas(model))
    sub_by_key = {_key(s): s for s in subs}
    sub_by_bed = {bedrooms(s): s for s in subs if bedrooms(s) is not None}
    area_by_key = {_key(a): a for a in areas}
    out = raw.copy()
    changes, warnings = [], []
    for i in raw.index:
        ch, wa = [], []
        s = str(raw.at[i, "property_sub_type"]).strip()
        if s in subs:
            canon = s
        elif _key(s) in sub_by_key:
            canon = sub_by_key[_key(s)]
        elif bedrooms(s) in sub_by_bed:
            canon = sub_by_bed[bedrooms(s)]
        else:
            canon = s
            wa.append(f"property_sub_type '{s}' is not one of the trained labels; scored as 'other'")
        if canon != raw.at[i, "property_sub_type"]:
            ch.append(f"property_sub_type: '{raw.at[i, 'property_sub_type']}' -> '{canon}'")
        out.at[i, "property_sub_type"] = canon

        a = re.sub(r"\s+", " ", str(raw.at[i, "area_name_en"])).strip()
        canon_a = a if a in area_by_key.values() else area_by_key.get(_key(a), a)
        if canon_a not in area_by_key.values():
            wa.append(f"area_name_en '{a}' was not seen in training; the prediction has no area information")
        if canon_a != raw.at[i, "area_name_en"]:
            ch.append(f"area_name_en: '{raw.at[i, 'area_name_en']}' -> '{canon_a}'")
        out.at[i, "area_name_en"] = canon_a

        r = str(raw.at[i, "reg_type"]).strip().capitalize()
        if r != raw.at[i, "reg_type"]:
            ch.append(f"reg_type: '{raw.at[i, 'reg_type']}' -> '{r}'")
        out.at[i, "reg_type"] = r
        changes.append(ch)
        warnings.append(wa)
    return out, changes, warnings


def raw_to_features(raw: pd.DataFrame, frequent) -> pd.DataFrame:
    """Raw endpoint records (RAW_FIELDS) -> the feature columns of features_spec.yaml v1.

    Assumes the fields were already validated (score.py does that). Returns every feature;
    the caller selects the ones its model uses with model_features(model).
    """
    start = pd.to_datetime(raw["contract_start_date"], format="%Y-%m-%d")
    size = raw["size_m2"].astype(float)
    return pd.DataFrame({
        "area_name_en": raw["area_name_en"].astype(str),
        "property_type_group": raw["property_type"].map(property_type_group),
        "bedrooms": raw["property_sub_type"].map(bedrooms).astype("float64"),
        "sub_type_group": raw["property_sub_type"].map(lambda s: sub_type_group(s, frequent)),
        "size_m2": size,
        "log_size_m2": np.log(size),
        "reg_type": raw["reg_type"].astype(str),
        "contract_year": start.dt.year.astype("int64"),
        "contract_month": start.dt.month.astype("int64"),
    }, index=raw.index)


def prepare(frame: pd.DataFrame, features) -> pd.DataFrame:
    """Feature columns -> the dtypes the pipeline was fitted on (strings as object, numbers as float)."""
    out = frame[list(features)].copy()
    for c in out.columns:       # Phase 1 checked: no categorical feature is ever null
        out[c] = out[c].astype(str) if c in CAT_FEATURES else pd.to_numeric(out[c], errors="coerce").astype("float64")
    return out
