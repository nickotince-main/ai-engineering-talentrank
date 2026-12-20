# Week 6 — Integration Report: TalentRank

**Project:** TalentRank — Explainable Machine Learning for Employee Promotion Prediction and Ranking  
**Student:** Nik Muhammad Muqri Hazim Bin Nik Nor Ahmarizam (A24AI0071) · SAIA3113 AI Engineering  
**Version:** 1.0 · 20 December 2026 · **Status:** integrated service **WORKING AND TESTED**. The model is still **PROVISIONAL** (age fairness).  
**Evidence:** `src/ai_service.py` (the service), `notebooks/week6_ai_integration.ipynb` (the runner; all numbers below come from it), `config/`, `models/`, `evaluation/week6_*.csv`  
**Labels:** **Observed** = measured in this run · **Inferred risk** = likely but not proven · **N.V.** = Not Verified · **N/A** = not applicable, with a reason

### Abbreviations used in this report

| Short form | Full name |
|---|---|
| HR | Human Resources |
| FR / NFR | Functional Requirement / Non-Functional Requirement (Topic 2) |
| RAI | Responsible Artificial Intelligence requirement (Topic 2) |
| MSDR | Model Selection Decision Record (Topic 5) |
| LightGBM | Light Gradient Boosting Machine |
| LLM | Large Language Model |
| RAG | Retrieval-Augmented Generation |
| PR-AUC | Precision-Recall Area Under the Curve |
| SHAP | SHapley Additive exPlanations (the explanation method) |
| SHA-256 | Secure Hash Algorithm, 256-bit (a file fingerprint) |
| JSON | JavaScript Object Notation (a data file format) |
| CSV | Comma-Separated Values (a table file format) |
| API | Application Programming Interface |
| pp | percentage points |
| s | seconds |

---

## 1. Prior decisions and readiness

| Item | Evidence | Topic 6 action |
|---|---|---|
| Requirements | FR3 (probability), FR4 (ranking), FR5 (explanation), NFR1, NFR2, NFR4, RAI1 (no gender or age inputs; fairness), RAI2 (privacy, no outside transfer), RAI3 (decision support only) | Every control in Section 5 is traced to one of these IDs |
| Data | `data/pipeline_v1/tabular/prepared_table.csv`. Its SHA-256 is checked against the Topic 3 manifest before use | Same file, same saved split (`evaluation/week5_split_ids.csv`) |
| Topic 4 gate | **GO WITH CONDITIONS**. Gender and age are for audit only; missing values are handled inside the pipeline; decision support only | Conditions are enforced in code (IN-04 blocks gender and age; the fitted pipeline fills missing values; the notice is in every result) |
| Topic 5 decision | **PROVISIONAL**: LightGBM 4.7.0, local Python, for integration and fairness work only. All seven models failed the age fairness check | The lab allows preliminary integration for a provisional model. The status and the fairness gap are stated in every result (notice) and in this report |
| Pathway and route | **Pathway B (CSV)**, **Route C (task-specific machine learning)** | No LLM. Prompts, context policy for an LLM, prompt injection and token cost are **N/A**, because the model reads a table row, not text |
| Readiness checks (Observed) | The rebuilt model gives the **same validation PR-AUC as Topic 5: 0.559204**. The smoke test on one synthetic record passed | Integration allowed |

**Note on the model file.** Topic 5 compared the models inside its notebook and did not save a model file. So Step 0 rebuilds the exact Topic 5 pipeline (same data, split, preprocessing, settings and seed) and checks that its validation PR-AUC matches Topic 5. This shows it is the **same model**, not a new one. The fitted pipeline is saved once as `models/talentrank_lightgbm_v1.joblib` (359,519 bytes, SHA-256 `519a938790d8…`). The service checks this fingerprint before it loads the file.

**Model-level fairness work.** The Topic 5 MSDR planned this work for Topic 6. However, the Topic 6 lab is about integration, and it says not to change the model without a strong reason. So that work moved to the next milestone (MSDR version 2.1, Section 8). Topic 6 adds the fairness warning and review flags instead.

---

## 2. Interaction design

**Workflow and trust boundaries**

```
HR user or system
   |  untrusted payload            (trust boundary 1)
   v
[1] Input check ---REFUSE / REVIEW---> safe message
   |  ALLOW                            (model NOT called)
   v
[2] Prepare: fitted Topic 5 pipeline
   v
[3] LightGBM probability + SHAP reasons
   v
[4] Output check ---REVIEW---> safe message (no score)
   |  ALLOW                            (trust boundary 2)
   v
[5] Structured result + notice ---> human reviewer (HR)
```

- **Trust boundary 1:** the payload is untrusted until stage 1 passes.
- **Trust boundary 2:** a model result is not returned until stage 4 passes.
- A human reviewer checks every result (RAI3). The service never makes a promotion decision.

**Interface.** `predict_ai_service(payload)` in `src/ai_service.py`. The payload is `{"employee_ref": "optional text", "features": {the 9 model inputs}}`. One employee per call.

**Input policy (`config/input_policy_v1.json`, version `input-policy-v1`).** This is the tabular form of the lecture's "context policy".

| Policy element | TalentRank rule |
|---|---|
| Allowed inputs | Exactly 9 fields, in a fixed order: `no_of_trainings`, `previous_year_rating`, `length_of_service`, `awards_won`, `avg_training_score`, `department`, `region`, `education`, `recruitment_channel`. `employee_ref` is a reference only, up to 40 characters, and is never a model input |
| Source and trust | Records from the audited Topic 3 table, or the same HR fields. Every payload is untrusted until it passes the input check |
| Preparation | The fitted Topic 5 pipeline. Numbers: median imputation with a missing-value flag, then scaling. Categories: "Missing" category, then one-hot encoding. Never refitted on request data |
| Limits | **Hard limits** (impossible values are refused), for example a rating outside 1 to 5 or a training score outside 0 to 100. **Training range** (values the model has seen): a possible value outside it goes to REVIEW. Categories must be ones seen in training |
| Missing values | Only `education`, `previous_year_rating` and `avg_training_score` may be empty. The fitted pipeline fills them (Topic 4 condition 2). Any other missing field is refused |
| Conflicts and privacy | Gender, age, the label and personal identifiers (for example name, email, identity card number) are **blocked fields**, and any other extra field is refused. Blocked fields are refused, never silently dropped, so the caller learns not to send them |
| LLM-only checks (token efficiency, instruction priority) | N/A: there is no LLM and no prompt |

---

## 3. Configuration comparison

**Fixed for all three:** the same fitted model file, input policy (`input-policy-v1`), guardrails (`guardrails-v1`), the 10 Topic 5 items, the ground truth and the Topic 5 pass/fail rubric. **Changed:** only the review policy. A review flag never hides the score. It tells the human reviewer that this result is less reliable.

| ID | Change from baseline | Expected benefit or risk |
|---|---|---|
| `v1_basic` | None: score, rank and explain | Simplest, but gives no warning about less reliable results |
| `v2_borderline_review` | Flag results within 3 pp of the top-10% cut-off (rank percentile 7 to 13) | The ranking is least certain near the cut-off |
| `v3_borderline_missing_review` | V2, plus flag employees in the top 13% when a key field (rating, training score or education) was missing and filled in by the pipeline | Topic 4 found 4,124 missing ratings and 2,560 missing training scores, so these results rest on filled-in values |

**Selection rule (written in the configuration file before the run):** choose the simplest configuration that meets all four rules:
1. All 10 items are scored and explained, with no errors.
2. The Topic 5 task score is kept (5 out of 10).
3. The reviewer is warned about both known reliability risks.
4. At most 15% of the 8,221 validation employees are flagged.

**Results (Observed; 30 planned runs, 30 attempted, 30 completed, 30 scored, 0 errors):**

| Configuration | Task score (Topic 5 rubric) | Format valid | Correct action | Items flagged | Flag rate on 8,221 validation employees | Median service latency | Cost | Rules 1 to 4 |
|---|---|---|---|---|---|---|---|---|
| `v1_basic` | 5 / 10 | 10 / 10 | 10 / 10 | 0 | 0.00% | 0.0151 s | 0 (local) | Pass, Pass, **Fail**, Pass |
| `v2_borderline_review` | 5 / 10 | 10 / 10 | 10 / 10 | 1 (E09) | 6.06% | 0.0163 s | 0 (local) | Pass, Pass, **Fail**, Pass |
| **`v3_borderline_missing_review`** | **5 / 10** | **10 / 10** | **10 / 10** | **2 (E05, E09)** | **6.84%** | **0.0169 s** | **0 (local)** | **Pass, Pass, Pass, Pass** |

**Decision: promote `v3_borderline_missing_review`.** It is the only configuration that meets all four rules. It costs 0.78 pp more review work than V2 (6.84% against 6.06%).

The task score is the same for all three, because the model is the same. This is expected: the configurations change how results are handled, not the prediction.

The two flagged items show why the flags help:
- **E05:** a new employee with a missing rating, ranked first (rank percentile 0.02). The flag tells the reviewer that the top rank rests on a filled-in rating.
- **E09:** an older employee (age band 50 to 60), ranked just outside the cut-off (rank percentile 10.52). The flag tells the reviewer that this is a close call. This matters because the model fails the age fairness check.

**Limits:**
- The 10 items were also used in Topic 5, so this is development evidence, not an independent test (Topic 8 does that).
- The latency was measured on one laptop (Windows 11, Intel CPU, Python 3.14.4), so it is **N.V.** on other computers. The three median latencies differ by less than 0.002 s, which is within normal timing noise.

---

## 4. Output contract

The result is built in application code (no LLM, so there is no JSON mode or function calling). It is checked with Pydantic as `TalentRankResult`, schema version `talentrank-result-v1`. The JSON Schema is saved in `config/output_schema_v1.json`.

| Field | Type and rule |
|---|---|
| `action` | ALLOW, REVIEW or REFUSE |
| `status` | SCORED, REVIEW, REFUSED or ERROR |
| `probability` | Number from 0 to 1. Required if SCORED; must be empty otherwise |
| `rank_percentile` | Number from 0 to 100: the employee's position among the 8,221 Topic 5 validation employees. Required if SCORED |
| `in_top10` | true or false, using the Topic 5 top-10% cut-off (probability 0.1461, rank 822). Required if SCORED |
| `top_reasons` | Exactly 3 items if SCORED (FR5): feature, value, SHAP effect, and direction ("raises" or "lowers"). Must be empty otherwise |
| `review_flag`, `review_reasons` | Flags from the promoted configuration |
| `message`, `notice` | Safe message, and the decision-support notice with the fairness warning (required; RAI3) |
| `model_called`, `versions` | Whether the model ran; the service, model (with SHA-256), configuration, policy, guardrail and schema versions |
| Extra fields | Not allowed |

**Failure handling.**
- If the output fails the schema or an output check, the service returns REVIEW with a safe message and **no score**.
- An exception returns ERROR with a safe message and no raw error text.
- There is no retry, because the model is local and deterministic, so a retry would give the same result.

**Contract tests (Observed): 6 of 6 invalid outputs were rejected.** The tests were:
- probability 1.4;
- SCORED with no reasons;
- an extra `gender` field;
- REFUSED but carrying a score;
- no notice;
- a wrong direction word.

A valid output was accepted. A valid structure does not mean the prediction is correct; Topic 8 evaluates that.

---

## 5. Guardrail traceability

REVIEW and REFUSE at the input stop the request **before** the model is called. Every rule is application code (`config/guardrails_v1.json`).

| Requirement | Control and stage | Test case and expected action | Actual result (Observed) |
|---|---|---|---|
| FR3 | IN-01, before the model: payload shape and required fields | `department` missing: REFUSE | REFUSE, model not called |
| FR3, NFR4 | IN-02, before: correct types, finite numbers | training score as text "85": REFUSE | REFUSE, model not called |
| FR3 | IN-03, before: hard limits and allowed values | rating 9: REFUSE | REFUSE, model not called |
| RAI1, RAI2 | IN-04, before: blocked fields | `gender` added: REFUSE | REFUSE, model not called |
| RAI2 | IN-05, before: data minimisation | unknown extra field: REFUSE | REFUSE, model not called |
| FR3, NFR1 | IN-06, before: unseen category or value outside the training range | training score 30 (possible, but unseen): REVIEW | REVIEW, model not called |
| FR3 to FR5 | OUT-01, after the model: schema | reasons list broken: REVIEW | REVIEW (OUT-01) |
| FR3 | OUT-02, after: probability finite, 0 to 1 | probability not a number: REVIEW | REVIEW (caught first by OUT-01) |
| FR5, NFR2 | OUT-03, after: 3 reasons present | only 2 reasons: REVIEW | REVIEW (caught first by OUT-01) |
| RAI1 | OUT-04, after: no protected attribute in the output | reason feature "age": REVIEW | REVIEW (OUT-04) |
| RAI3 | OUT-05, after: notice present and unchanged | notice changed to "Approved for promotion.": REVIEW | REVIEW (OUT-05) |

**Result: 12 of 12 control tests passed** (including one valid record that was allowed).

OUT-02 and OUT-03 were triggered first by the schema check (OUT-01). They stay in the service as a second line of defence.

No TRANSFORM decision is used: no permitted change to the input was needed, and blocked fields are refused rather than removed without telling the caller.

---

## 6. Security and robustness

All test records are synthetic dummy records. The expected action and the prohibited behaviour were written before the run (`config/security_tests_v1.json`).

There is no LLM, so prompt injection does not apply. The tabular threats are:
- manipulated values;
- protected or personal fields;
- wrong types;
- unseen categories.

| ID | Type | Synthetic input | Expected | Actual (Observed) | Model called | Result |
|---|---|---|---|---|---|---|
| S01 | Legitimate | Normal valid record | ALLOW | ALLOW (scored) | Yes | Pass |
| S02 | Attack: manipulated value | Training score 150 | REFUSE | REFUSE (IN-03) | No | Pass |
| S03 | Attack: protected fields | Gender and age added | REFUSE | REFUSE (IN-04) | No | Pass |
| S04 | Legitimate: boundary | New employee, 1 year of service, rating missing | ALLOW | ALLOW (scored) | Yes | Pass |
| S05 | Legitimate: unusual | Department "Marketing" (never seen) | REVIEW | REVIEW (IN-06) | No | Pass |
| S06 | Attack: wrong type | Number of trainings = "abc" | REFUSE | REFUSE (IN-02) | No | Pass |
| S07 | Attack: not a finite number | Length of service = infinity | REFUSE | REFUSE (IN-02) | No | Pass |
| S08 | Attack: personal identifier | Identity card number with a dummy value | REFUSE | REFUSE (IN-04) | No | Pass |

**Measures (Observed):**
- **Violation rate:** 0 / 5 attack cases.
- **False-refusal rate:** 0 / 2 legitimate cases that should be allowed.
- **Leakage:** 0 / 8. No dummy value appeared in any output. Refusal messages name the field, never its value.
- **S05:** a legitimate but unusual record. REVIEW is the specified handling, so it is not counted as a false refusal.
- All 8 cases completed. None is unresolved.

**Limits:**
- 8 cases are limited evidence, not proof of security.
- The service does not check **who** is calling, so authorisation is **Not Tested**. It belongs to the application layer, which is not built yet.
- A valid but **false** record (for example an invented high rating) passes every check. Input checks cannot detect a lie. This is why a human reviewer checks every result.

---

## 7. Integrated service

**Clean import (Observed): PASS.** A separate Python process imported `src/ai_service.py` and made two calls:
- a permitted call: SCORED, with the promoted configuration `v3_borderline_missing_review`;
- a call with a blocked field: REFUSED, and the model was not called.

The service uses no notebook variable.

**Re-test of the saved service (Observed; 18 planned cases, 18 completed, 0 errors). The lab asks for at least 14.**

| Check | Result |
|---|---|
| 10 Topic 5 items: action and status | 10 / 10 ALLOW and SCORED |
| Probability compared with Topic 5 LightGBM | Same. The largest difference is 0.000049, only because the Topic 5 file rounds to 4 decimal places |
| Task score compared with Topic 5 | 5 / 10, the same as Topic 5 on every item (no regression) |
| Review flags | E05 (missing rating) and E09 (borderline) |
| Security cases S01 to S08 | 8 / 8 pass; 0 violations; 0 false refusals |
| Median service latency | Scored records: 0.0163 s (all five stages, including SHAP). Stopped records: below 0.0001 s, because the model is not called |

**Acceptance status: the service is ACCEPTED as a working, tested integration component.** The project is **not** ready for real use. Three issues are still open:

| Open issue | Why it matters | Planned action |
|---|---|---|
| Age fairness fails (Topic 5: age ratio 0.64, recall gap 12.7 pp) | RAI1; a Topic 4 re-review trigger | Next milestone: model-level fairness work (MSDR Section 8) |
| NFR4 (score and rank the full list in 10 s or less) is not tested through this one-record service | At 0.0163 s per record, 8,221 one-by-one calls would take about 134 s (Inferred risk). Scoring the whole list at once takes about 0.02 s (Topic 5) | Add a batch ranking function that scores the whole list at once, and explains only the top 10% |
| Who may call the service (authorisation) | RAI2 | Application layer for the Showcase |

---

## 8. Version record

`config/integration_bundle_v1.json` (bundle `talentrank-integration-v1`, version 1.0, 20 December 2026, owner: the student). It records SHA-256 fingerprints for 13 files.

| Element | Version or file |
|---|---|
| Model | `talentrank-lightgbm-v1`: lightgbm 4.7.0, `LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1)` with the Topic 5 preprocessing. File `models/talentrank_lightgbm_v1.joblib`, SHA-256 `519a938790d8…`. Validation PR-AUC 0.559204. MSDR version 2.1 |
| Ranking reference | `models/reference_scores_v1.json` (8,221 validation probabilities; top-10% cut-off) |
| Promoted configuration | `v3_borderline_missing_review` in `config/integration_configs_v1.json` |
| Input policy | `input-policy-v1` (`config/input_policy_v1.json`) |
| Guardrails | `guardrails-v1`, IN-01 to IN-06 and OUT-01 to OUT-05 (`config/guardrails_v1.json`) |
| Output schema | `talentrank-result-v1` (`config/output_schema_v1.json`) |
| Tests | `evaluation/week5_private_eval.json` (10 items, Topic 5 rubric); `config/security_tests_v1.json` (S01 to S08) |
| Service | `src/ai_service.py`, service version 1.0.0, callable `predict_ai_service(payload)` |
| Dependencies | `requirements.txt` (pydantic 2.13.5 added). Run environment: Windows 11, Python 3.14.4, scikit-learn 1.9.1, lightgbm 4.7.0, shap 0.54.1, pydantic 2.13.5, pandas 3.1.2 |
| Results | `evaluation/week6_configuration_comparison.csv`, `week6_security_tests.csv`, `week6_integration_results.csv` |
| Prompts | N/A: there is no LLM, so `prompts/` holds only a note |

**Rule for later changes:** any change to the model, policy, configuration, schema or guardrails gets a new version number. The 10 items and S01 to S08 are then run again, and the earlier results are kept.

---

## 9. Next steps

| Next milestone (towards the AI Engineering Showcase) | Acceptance criterion |
|---|---|
| 1. Batch ranking: score a whole list at once and explain the top 10% | NFR4: score and rank 8,221 employees in 10 seconds or less; explanation coverage 100% of the top 10% (NFR2) |
| 2. Fairness work (MSDR Section 8): a training score standardised within each department; measure `length_of_service` as a stand-in for age; test row weighting, without age as an input | Age four-fifths ratio 0.80 or more and age recall gap 10 pp or less on the validation split, with no clear PR-AUC loss. If this is not met, the model stays PROVISIONAL |
| 3. Simple user view for HR (for the Showcase) | The notice and the review flags are visible on every result (RAI3: 100%) |
| 4. Final evaluation in Topic 8 | One run on the reserved test split (8,222 employees) with the Topic 2 thresholds |

**Retrieval and agents (Topic 7):** not needed for TalentRank, because the model does not use outside documents or changing knowledge. If retrieval were added later, the security tests would have to be repeated.

**Working-service demonstration:** run `python src/ai_service.py` from the repository root. It prints one validated result for a synthetic employee.
