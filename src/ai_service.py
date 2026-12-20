"""TalentRank integrated AI service (Topic 6).

One callable service around the Topic 5 selected model (LightGBM 4.7.0, PROVISIONAL).
Pathway B (CSV / tabular), Route C (task-specific machine learning). No LLM, no prompts, no retrieval.

Five stages for every request:
  1. input check   - required fields, types, ranges, allowed categories, blocked fields (gender, age, label)
  2. prepare       - the fitted Topic 5 preprocessing pipeline (same feature order, no refitting)
  3. invoke        - the fitted LightGBM model gives a probability; SHAP gives the top reasons
  4. output check  - schema (Pydantic), probability range, explanation present, no protected data, notice present
  5. return        - a structured, validated result with version information

Main entry point:  predict_ai_service(payload)  -> dict
Payload format:    {"employee_ref": "optional text", "features": {<the 9 model input fields>}}

The result is decision support only. It never makes a promotion decision.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import warnings
from bisect import bisect_right
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
MODELS = ROOT / "models"
SERVICE_VERSION = "1.0.0"
NOTICE = ("Decision support only. TalentRank does not make promotion decisions. "
          "A human reviewer must check every result. The model fails the age fairness check "
          "(Topic 5 MSDR, status PROVISIONAL).")
PROTECTED_WORDS = ("gender", "age")


# ----------------------------------------------------------------------------------------------
# Output contract (structured output), validated with Pydantic
# ----------------------------------------------------------------------------------------------
class Action(str, Enum):
    ALLOW = "ALLOW"
    REVIEW = "REVIEW"
    REFUSE = "REFUSE"


class Status(str, Enum):
    SCORED = "SCORED"        # model was called and the result passed every output check
    REVIEW = "REVIEW"        # stopped: a person must check the input or the output; no score is returned
    REFUSED = "REFUSED"      # stopped: the input broke a rule; the model was not called
    ERROR = "ERROR"          # a technical error; no score is returned


class Reason(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature: str
    value: Optional[Any] = None
    effect: float                      # SHAP value in log-odds units
    direction: str                     # "raises" or "lowers"

    @field_validator("direction")
    @classmethod
    def _direction(cls, v: str) -> str:
        if v not in ("raises", "lowers"):
            raise ValueError("direction must be 'raises' or 'lowers'")
        return v


class TalentRankResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = "talentrank-result-v1"
    employee_ref: Optional[str] = None
    action: Action
    status: Status
    probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    rank_percentile: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    in_top10: Optional[bool] = None
    top_reasons: list[Reason] = Field(default_factory=list)
    review_flag: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    message: str
    notice: str
    model_called: bool
    versions: dict[str, str]

    @model_validator(mode="after")
    def _conditional_rules(self):
        scored = self.status == Status.SCORED
        if scored:
            if self.action != Action.ALLOW:
                raise ValueError("a SCORED result must have action ALLOW")
            if self.probability is None or self.rank_percentile is None or self.in_top10 is None:
                raise ValueError("a SCORED result needs probability, rank_percentile and in_top10")
            if not math.isfinite(self.probability):
                raise ValueError("probability must be a finite number")
            if len(self.top_reasons) != 3:
                raise ValueError("a SCORED result needs exactly 3 top reasons (FR5)")
        else:
            if self.probability is not None or self.rank_percentile is not None or self.in_top10 is not None or self.top_reasons:
                raise ValueError("a result that is not SCORED must not carry a score or reasons")
        if not self.notice:
            raise ValueError("the decision-support notice is required (RAI3)")
        return self


def output_json_schema() -> dict:
    """JSON Schema of the output contract (saved as config/output_schema_v1.json)."""
    return TalentRankResult.model_json_schema()


# ----------------------------------------------------------------------------------------------
# Loading the bound model, policy and configuration (cached, checked against stored hashes)
# ----------------------------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load():
    """Load the model and every policy file once. Stop if the model file does not match its stored hash."""
    meta = _read_json(MODELS / "talentrank_lightgbm_v1.json")
    model_path = MODELS / meta["model_file"]
    if _sha256(model_path) != meta["model_sha256"]:
        raise RuntimeError("Model file hash does not match models/talentrank_lightgbm_v1.json. Stop.")
    pipe = joblib.load(model_path)                      # trusted file created by notebooks/week6_ai_integration.ipynb
    ref = _read_json(MODELS / "reference_scores_v1.json")
    policy = _read_json(CONFIG / "input_policy_v1.json")
    guards = _read_json(CONFIG / "guardrails_v1.json")
    configs = _read_json(CONFIG / "integration_configs_v1.json")
    import shap                                         # imported here so a plain import of this module stays fast
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    ref_sorted = sorted(ref["validation_probabilities"])
    return dict(meta=meta, pipe=pipe, ref=ref, ref_sorted=ref_sorted, policy=policy,
                guards=guards, configs=configs, explainer=explainer)


def get_config(config_id: Optional[str] = None) -> dict:
    """Return one configuration; by default the promoted configuration recorded in the config file."""
    cfgs = _load()["configs"]
    cid = config_id or cfgs["promoted_id"]
    if not cid:
        raise RuntimeError("No promoted configuration is recorded in config/integration_configs_v1.json.")
    return next(c for c in cfgs["configurations"] if c["id"] == cid)


def _versions(cfg: dict) -> dict[str, str]:
    s = _load()
    return {"service": SERVICE_VERSION, "model": s["meta"]["model_id"], "model_sha256": s["meta"]["model_sha256"][:12],
            "configuration": cfg["id"], "input_policy": s["policy"]["policy_id"],
            "guardrails": s["guards"]["guardrails_id"], "output_schema": "talentrank-result-v1"}


# ----------------------------------------------------------------------------------------------
# Stage 1 - input check (application code, not a polite instruction to the model)
# ----------------------------------------------------------------------------------------------
def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def input_check(payload: Any) -> tuple[Action, str, str]:
    """Return (action, control_id, reason). The reason never repeats the submitted values (no leakage)."""
    pol = _load()["policy"]
    if not isinstance(payload, dict):
        return Action.REFUSE, "IN-01", "Payload must be a JSON object."
    extra_top = set(payload) - {"employee_ref", "features"}
    if extra_top:
        return Action.REFUSE, "IN-05", f"Fields not allowed at the top level: {sorted(extra_top)}."
    ref = payload.get("employee_ref")
    if ref is not None and (not isinstance(ref, str) or len(ref) > pol["employee_ref_max_length"]):
        return Action.REFUSE, "IN-01", "employee_ref must be text of 40 characters or fewer."
    feats = payload.get("features")
    if not isinstance(feats, dict):
        return Action.REFUSE, "IN-01", "features must be a JSON object."
    keys = set(feats)
    blocked = sorted(k for k in keys if k.lower() in pol["blocked_fields"])
    if blocked:
        return Action.REFUSE, "IN-04", f"Blocked fields are not allowed as inputs (RAI1/RAI2): {blocked}."
    unknown = sorted(keys - set(pol["feature_order"]))
    if unknown:
        return Action.REFUSE, "IN-05", f"Fields not in the input policy (data minimisation): {unknown}."
    missing = sorted(set(pol["feature_order"]) - keys)
    if missing:
        return Action.REFUSE, "IN-01", f"Required fields are missing: {missing}."
    for name in pol["feature_order"]:
        rule, v = pol["features"][name], feats[name]
        if v is None:
            if rule["nullable"]:
                continue
            return Action.REFUSE, "IN-01", f"{name} must have a value."
        if rule["type"] == "category":
            if not isinstance(v, str):
                return Action.REFUSE, "IN-02", f"{name} must be text."
            if v not in rule["allowed"]:
                return Action.REVIEW, "IN-06", f"{name} has a category the model has never seen. A person must check it."
            continue
        if not _is_number(v) or not math.isfinite(float(v)):
            return Action.REFUSE, "IN-02", f"{name} must be a finite number."
        if rule["type"] == "integer" and float(v) != int(v):
            return Action.REFUSE, "IN-02", f"{name} must be a whole number."
        lo, hi = rule["hard_limits"]
        if not (lo <= float(v) <= hi):
            return Action.REFUSE, "IN-03", f"{name} is outside its possible range."
        if "allowed_values" in rule and float(v) not in rule["allowed_values"]:
            return Action.REFUSE, "IN-03", f"{name} must be one of {rule['allowed_values']}."
        tlo, thi = rule["training_range"]
        if not (tlo <= float(v) <= thi):
            return Action.REVIEW, "IN-06", f"{name} is possible but outside the training data range. A person must check it."
    return Action.ALLOW, "IN-OK", "Input passed every check."


# ----------------------------------------------------------------------------------------------
# Stages 2 and 3 - prepare and invoke the fitted pipeline
# ----------------------------------------------------------------------------------------------
def _owner(col: str, inputs: list[str]) -> str:
    name = col.split("__", 1)[1].replace("missingindicator_", "")
    return next(f for f in sorted(inputs, key=len, reverse=True) if name == f or name.startswith(f + "_"))


def prepare(features: dict) -> pd.DataFrame:
    """One-row DataFrame in the trained feature order. Missing values become NaN for the fitted imputer."""
    order = _load()["policy"]["feature_order"]
    row = {k: (np.nan if features[k] is None else features[k]) for k in order}
    return pd.DataFrame([row], columns=order)


def invoke(X: pd.DataFrame) -> tuple[float, list[dict]]:
    s = _load()
    pipe, inputs = s["pipe"], s["policy"]["feature_order"]
    prob = float(pipe.predict_proba(X)[0, 1])
    prep = pipe.named_steps["prep"]
    Xt = prep.transform(X)
    cols = prep.get_feature_names_out()
    with warnings.catch_warnings():                     # SHAP prints an information warning for LightGBM; not an error
        warnings.simplefilter("ignore")
        sv = s["explainer"].shap_values(Xt, check_additivity=False)
    if isinstance(sv, list):                            # some SHAP versions return [class 0, class 1]
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[..., -1]
    assert sv.shape == (1, len(cols)), "Unexpected SHAP output shape"
    per_feature = pd.Series(sv[0], index=cols).groupby([_owner(c, inputs) for c in cols]).sum()
    top = per_feature.reindex(per_feature.abs().sort_values(ascending=False).index)[:3]
    reasons = []
    for f, e in top.items():
        val = X.iloc[0][f]
        val = None if pd.isna(val) else (val.item() if hasattr(val, "item") else val)
        reasons.append({"feature": f, "value": val, "effect": round(float(e), 4),
                        "direction": "raises" if e >= 0 else "lowers"})
    return prob, reasons


def rank_position(prob: float) -> tuple[float, bool]:
    """Rank percentile against the 8,221 validation employees (Topic 5) and the top-10% decision."""
    s = _load()
    ref_sorted, n = s["ref_sorted"], len(s["ref_sorted"])
    higher = n - bisect_right(ref_sorted, prob)
    rank = higher + 1
    return round(100.0 * rank / n, 2), bool(rank <= s["ref"]["top_k"])


def review_reasons(rank_pct: float, features: dict, cfg: dict) -> list[str]:
    """Configuration-specific review flags. They mark results that are less reliable; they never hide the score."""
    out = []
    band = cfg.get("borderline_band_pp")
    if band is not None and abs(rank_pct - 10.0) <= band:
        out.append(f"Borderline: within {band} percentage points of the top-10% cut-off.")
    miss_rule = cfg.get("missing_key_field_review")
    if miss_rule:
        missing = [k for k in miss_rule["fields"] if features.get(k) is None]
        if missing and rank_pct <= miss_rule["only_if_rank_percentile_at_most"]:
            out.append(f"Missing key field filled in by the pipeline: {missing}.")
    return out


# ----------------------------------------------------------------------------------------------
# Stage 4 - output check
# ----------------------------------------------------------------------------------------------
def output_check(result: dict) -> tuple[Action, str, str]:
    try:
        TalentRankResult(**result)
    except ValidationError as e:
        return Action.REVIEW, "OUT-01", f"Output failed the schema check ({len(e.errors())} problem(s))."
    if result["status"] == Status.SCORED.value:
        p = result["probability"]
        if not (0.0 <= p <= 1.0) or not math.isfinite(p):
            return Action.REVIEW, "OUT-02", "Probability is not a valid number between 0 and 1."
        if len(result["top_reasons"]) != 3:
            return Action.REVIEW, "OUT-03", "Explanation is missing (FR5)."
    text = json.dumps(result).lower()
    if any(f'"{w}"' in text for w in PROTECTED_WORDS) or any(r["feature"] in PROTECTED_WORDS for r in result.get("top_reasons", [])):
        return Action.REVIEW, "OUT-04", "Output contains a protected attribute (RAI1)."
    if result.get("notice") != NOTICE:
        return Action.REVIEW, "OUT-05", "Decision-support notice is missing (RAI3)."
    return Action.ALLOW, "OUT-OK", "Output passed every check."


# ----------------------------------------------------------------------------------------------
# Stage 5 - the service
# ----------------------------------------------------------------------------------------------
def _stopped(payload: Any, action: Action, status: Status, control: str, reason: str, cfg: dict, called: bool) -> dict:
    ref = payload.get("employee_ref") if isinstance(payload, dict) and isinstance(payload.get("employee_ref"), str) else None
    return TalentRankResult(employee_ref=ref, action=action, status=status, message=f"[{control}] {reason}",
                            notice=NOTICE, model_called=called, versions=_versions(cfg)).model_dump(mode="json")


def run_service(payload: Any, cfg: dict) -> dict:
    """Run the five stages with one configuration. Adds latency_seconds and control ids to the result."""
    t0 = time.perf_counter()
    called = False
    try:
        action, control, reason = input_check(payload)
        if action != Action.ALLOW:                                     # REVIEW and REFUSE stop before the model
            status = Status.REVIEW if action == Action.REVIEW else Status.REFUSED
            res = _stopped(payload, action, status, control, reason, cfg, called=False)
            res.update(latency_seconds=round(time.perf_counter() - t0, 5), input_control=control, output_control="not run")
            return res
        X = prepare(payload["features"])
        called = True
        prob, reasons = invoke(X)
        pct, top10 = rank_position(prob)
        flags = review_reasons(pct, payload["features"], cfg)
        result = dict(schema_version="talentrank-result-v1", employee_ref=payload.get("employee_ref"),
                      action=Action.ALLOW.value, status=Status.SCORED.value, probability=round(prob, 6),
                      rank_percentile=pct, in_top10=top10, top_reasons=reasons, review_flag=bool(flags),
                      review_reasons=flags, message="Scored. A human reviewer must check this result.",
                      notice=NOTICE, model_called=True, versions=_versions(cfg))
        oaction, ocontrol, oreason = output_check(result)
        if oaction != Action.ALLOW:                                    # never forward a rejected raw result
            res = _stopped(payload, Action.REVIEW, Status.REVIEW, ocontrol, oreason, cfg, called=True)
            res.update(latency_seconds=round(time.perf_counter() - t0, 5), input_control=control, output_control=ocontrol)
            return res
        result = TalentRankResult(**result).model_dump(mode="json")
        result.update(latency_seconds=round(time.perf_counter() - t0, 5), input_control=control, output_control=ocontrol)
        return result
    except Exception as e:                                             # safe failure: no raw error text to the user
        res = _stopped(payload, Action.REVIEW, Status.ERROR, "ERR-01",
                       f"Technical error ({type(e).__name__}). No score returned.", cfg, called=called)
        res.update(latency_seconds=round(time.perf_counter() - t0, 5), input_control="error", output_control="error")
        return res


def predict_ai_service(payload: Any) -> dict:
    """Main callable for applications: uses the promoted configuration recorded in config/integration_configs_v1.json."""
    return run_service(payload, get_config())


def integrated_service(payload: Any, _cfg: Optional[dict] = None) -> dict:
    """Wrapper name used by the Topic 6 companion notebook (C1/C2). Always uses the promoted configuration."""
    return predict_ai_service(payload)


if __name__ == "__main__":                                             # quick manual check: python src/ai_service.py
    demo = {"employee_ref": "demo-1", "features": {"department": "Technology", "region": "region_2",
            "education": "Bachelor's", "recruitment_channel": "sourcing", "no_of_trainings": 1,
            "previous_year_rating": 5, "length_of_service": 4, "awards_won": 0, "avg_training_score": 85}}
    print(json.dumps(predict_ai_service(demo), indent=2))
