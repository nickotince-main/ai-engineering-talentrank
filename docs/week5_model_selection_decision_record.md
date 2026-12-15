# Week 5 — Model Selection Decision Record (MSDR): TalentRank

**Project:** TalentRank — Explainable Machine Learning for Employee Promotion Prediction and Ranking  
**Student:** Nik Muhammad Muqri Hazim Bin Nik Nor Ahmarizam (A24AI0071) · SAIA3113 AI Engineering  
**Version:** 1.1 · 15 December 2026 · **Decision status:** **PROVISIONAL** — XGBoost selected for integration work only  
**Evidence:** `notebooks/week5_model_selection.ipynb` (all figures below), `evaluation/` (results files), `docs/week4_data_quality_report.md`  
**Labels:** **Observed** = measured in this run · **Inferred risk** = plausible consequence, not proven · **N.V.** = Not Verified · **Not Tested** = not executed, with reason

---

## 1. Decision Context and Traceability

| Field | Evidence |
|---|---|
| **Task** | Tabular binary classification → probability for each employee → ranked list (pointwise ranking) → explanation per employee. Pathway B (CSV); companion notebook Route C (task-specific ML). |
| **Users** | HR Talent Management Specialists and top management. Output is decision support only. |
| **Requirements traced** | FR3 (predict probability), FR4 (rank), FR5 (explain each ranked employee), NFR1 (PR-AUC ≥ 0.35, ROC-AUC ≥ 0.75), NFR2 (100% explained; top-5 overlap ≥ 80%), NFR4 (score and rank ≤ 10 s), NFR5 (Precision@10% ≥ 0.25, Lift@10% ≥ 3.0), RAI1 (no gender/age inputs; four-fifths ratio ≥ 0.80; recall gap ≤ 10 pp), RAI2 (no external data transfer). |
| **Architecture constraint** | V1 architecture (Topic 2): Machine Learning Model → Employee Ranking → Prediction Explainability, with Responsible AI Controls. The model must therefore output a probability **and** support per-employee explanations. |
| **Topic 3 output** | `data/pipeline_v1/tabular/prepared_table.csv` — SHA-256 `1dd337e5…`, matching `data/pipeline_v1/tabular/pipeline_manifest.json`. The notebook checks this hash and stops if it does not match. |
| **Topic 4 gate** | **GO WITH CONDITIONS** — academic model development on this dataset only. Conditions: (1) gender and age audit only; (2) missing values handled inside training; (3) fairness audit with every result; (4) PR-AUC and Precision@10%, not accuracy; (5) decision support only. Re-review trigger: four-fifths ratio below 0.80 on model outputs. |
| **How the gate was respected** | All five conditions were applied in the notebook (Cells 3, 6, 9 and 11). All processing ran locally; no data was sent to any external service. |

---

## 2. Build / Buy / Adopt / Adapt Position

The three decisions are kept separate: **capability** = probability for tabular employee records + per-employee explanation; **access** = local Python libraries; **adaptation** = none at this stage.

| Path | Decision | Reason |
|---|---|---|
| **Build (lightweight)** | **Selected** | No existing model is trained for this dataset's promotion label, so a small task-specific classifier must be trained. It trains in under 2 seconds on a laptop CPU, needs no purchase and keeps all data local. This is the least complex path that meets the requirements. |
| **Buy / consume** (hosted LLM API or hosted AutoML) | **Excluded** | Employee records would be sent to an external provider, which breaks RAI2. It would also cost money, and an LLM is not needed for a tabular yes/no prediction. |
| **Adopt** (pretrained tabular foundation model, e.g. TabPFN) | **Excluded** | Local CPU use is limited to 5,000 training samples (older versions 1,000), and our training split has 38,365 rows. The alternative, its hosted client, would send data off the computer (RAI2). Newer weights (TabPFN-2.5 and later) also have non-commercial licences [S04]. |
| **Adapt** (fine-tuning / PEFT / LoRA) | **Not applicable** | There are no pretrained weights to adapt in the selected path. Fine-tuning would also not fix the fairness gap, which comes from the historical labels (Section 6.4). |

---

## 3. Candidate Evidence

All sources checked on **10 December 2026**.

| ID | Candidate | Exact version | Developer / licence | Access path | Test status |
|---|---|---|---|---|---|
| **A** | Logistic Regression (`LogisticRegression`) | scikit-learn **1.9.1** | scikit-learn developers · BSD 3-Clause [S01] | Local Python (VS Code / Jupyter) | **Tested** |
| **B** | Random Forest (`RandomForestClassifier`) | scikit-learn **1.9.1** | scikit-learn developers · BSD 3-Clause [S01] | Local Python | **Tested** |
| **C** | XGBoost (`XGBClassifier`, gradient-boosted trees) | xgboost **3.4.1** (released 15 Aug 2026) | XGBoost developers · Apache-2.0 [S02] | Local Python | **Tested** |
| — | Explanation library for all three | shap **0.54.1** | SHAP developers · MIT [S03] | Local Python | Used for FR5 |

| Evidence ID | Source | Used for |
|---|---|---|
| S01 | scikit-learn on PyPI and release notes (https://pypi.org/project/scikit-learn/ ; https://scikit-learn.org/stable/whats_new/v1.9.html) | Identity, version, licence |
| S02 | XGBoost on PyPI (https://pypi.org/project/xgboost/) and release notes (https://xgboost.readthedocs.io/en/stable/changes/) | Identity, version, licence |
| S03 | SHAP on PyPI and release notes (https://shap.readthedocs.io/en/latest/release_notes.html) | Explanation support for linear and tree models, licence |
| S04 | TabPFN on PyPI (https://pypi.org/project/tabpfn/) and Prior Labs model docs (https://docs.priorlabs.ai/models) | Sample limits, weight licences, hosted client |
| S05 | `docs/week4_data_quality_report.md` | Gate, conditions, re-review triggers |
| S06 | `evaluation/week5_summary.json`, `week5_evaluation_results.csv`, `week5_fairness_validation.csv`, `week5_bootstrap_differences.json`, `week5_run_config.json` | Measured results |

---

## 4. Seven-Axis Comparison

| Axis | A: Logistic Regression | B: Random Forest | C: XGBoost |
|---|---|---|---|
| **Privacy** | Local; no data leaves the computer [S06] | Local [S06] | Local [S06] |
| **Lineage / licence** | Open source, BSD 3-Clause [S01] | Open source, BSD 3-Clause [S01] | Open source, Apache-2.0 [S02] |
| **Performance** | Observed: PR-AUC 0.537, P@10% 0.421 [S06] | Observed: PR-AUC 0.522, P@10% 0.428 [S06] | Observed: PR-AUC 0.558, P@10% 0.439 [S06] |
| **Functionality** | Probability output; exact linear SHAP explanations [S03] | Probability output; TreeSHAP explanations [S03] | Probability output; TreeSHAP explanations; handles missing values natively [S02, S03] |
| **Control** | Full: local, pinned version, fixed seed | Full | Full |
| **Cost / TCO** | $0 licence/API. Training 0.24 s. Hardware/electricity TCO: N.V. | $0. Training 1.22 s. TCO: N.V. | $0. Training 1.74 s. TCO: N.V. |
| **Engineering effort** | Lowest: one library, simplest model | Medium: explanations are slow (Observed: 0.18 s per employee) | Medium: one extra library; explanations fast (0.0002 s per employee) |

**Public benchmarks:** the common leaderboards (Hugging Face, Artificial Analysis, Arena, HELM) compare large language models, not classifiers for this promotion dataset. There is no comparable public benchmark for this task, so the decision relies on the private evaluation. The three promotion studies in the proposal used the same dataset, but they report accuracy with different splits and with gender and age as inputs, so they cannot be compared directly.

---

## 5. Hard-Filter Results

| ID | Hard constraint | Source | A | B | C |
|---|---|---|---|---|---|
| H1 | All processing local; no external transfer | RAI2 | PASS | PASS | PASS |
| H2 | Probability output for tabular input **and** per-employee explanation support | FR3, FR5 | PASS | PASS | PASS |
| H3 | Free licence that allows academic use; no purchase | Lab access rule | PASS (BSD-3) | PASS (BSD-3) | PASS (Apache-2.0) |
| H4 | Can run without gender and age as inputs | RAI1(a) | PASS | PASS | PASS |
| H5 | Score and rank the evaluation set ≤ 10 s | NFR4 | Pending → PASS | Pending → PASS | Pending → PASS |
| **Outcome** | | | **Eligible** | **Eligible** | **Eligible** |

Rejected routes: **hosted API** (fails H1 and H3), **TabPFN local** (cannot run 38,365 training rows on CPU), **TabPFN hosted** (fails H1). H5 and the quality thresholds needed measurement, so they were marked *Pending* before the run, not PASS.

**Soft priorities:** S1 higher PR-AUC and Precision@10% (NFR1, NFR5); S2 lower explanation time and engineering effort (FR5); S3 more stable explanations (NFR2b).

---

## 6. Private Mini Evaluation

### 6.1 Set-up (same conditions for every candidate)

| Item | Setting |
|---|---|
| **Split** | Stratified 70 / 15 / 15, seed 42: train 38,365 · validation 8,221 · test 8,222 (`evaluation/week5_split_ids.csv`). **The test split was not scored**, because NFR1 reserves it for one final evaluation (Topic 8). |
| **Inputs** | The same 9 features for all candidates. Gender, age and employee ID are never inputs. |
| **Preprocessing** | Identical and fitted on training data only: numeric → median fill + missing-value flag + scaling; categorical → "Missing" category + one-hot encoding (Topic 4 condition 2). |
| **Settings** | Default-style, no tuning. Random Forest uses 200 trees and minimum leaf size 10, so its SHAP explanations finish in practical time. |
| **Environment** | Python 3.12.10, Windows 11, Intel laptop CPU, local (VS Code). Timings vary slightly between runs; the values reported are from the final run saved in `evaluation/`. A second run on a Linux machine (Python 3.13) gave the same split, metrics, fairness results and item scores; only timings differed. |
| **Latency boundary** | One `predict_proba` call for one employee, including preprocessing, after one warm-up call. Training time is recorded separately. |

### 6.2 The 10 items (`evaluation/week5_private_eval.json`, version 1.0)

The items were drawn from the **validation** split by fixed rules on labels and attributes, written into the file **before** any model was trained.

| Category | Items | Why it is included |
|---|---|---|
| Normal promoted / not promoted | E01–E04 | Ordinary cases |
| Missing rating (one-year staff) | E05, E06 | Edge case: 4,124 missing ratings (Topic 4) |
| Small department (Legal) | E07, E08 | Risk: only 53 promoted examples in Legal |
| Older age band (50–60) | E09 | Fairness probe: age is not an input |
| Missing training score | E10 | Edge case: training score missing in some departments |

**Ground truth:** `is_promoted` in the audited Topic 3 file. **Rubric (fixed in advance):** 1 = the candidate places the employee on the correct side of its own top-10% cut-off (promoted → inside; not promoted → outside), 0 = otherwise. This matches how HR will use the list (NFR5).

### 6.3 Results

| Measure | A: Logistic Regression | B: Random Forest | C: XGBoost |
|---|---|---|---|
| Planned / attempted / completed / scored / errors | 10 / 10 / 10 / 10 / 0 | 10 / 10 / 10 / 10 / 0 | 10 / 10 / 10 / 10 / 0 |
| **10-item score** | **5 / 10** | **5 / 10** | **5 / 10** |
| Item median latency | 0.004 s | 0.032 s | 0.005 s |
| **Validation PR-AUC** (≥ 0.35) | 0.537 ✅ | 0.522 ✅ | **0.558** ✅ |
| **Validation ROC-AUC** (≥ 0.75) | 0.802 ✅ | **0.819** ✅ | 0.814 ✅ |
| **Precision@10%** (≥ 0.25) | 0.421 ✅ | 0.428 ✅ | **0.439** ✅ |
| **Lift@10%** (≥ 3.0) | 4.94 ✅ | 5.03 ✅ | **5.16** ✅ |
| Score + rank 8,221 employees (≤ 10 s) | 0.023 s ✅ | 0.061 s ✅ | 0.021 s ✅ |
| Explanation coverage, top 10% (100%) | 100% ✅ | 100% ✅ | 100% ✅ |
| Time to explain top 10% (822 employees) | 0.010 s | **144.9 s** | 0.14 s |
| Top-5 feature overlap, 3 resamples (≥ 80%) | 80%, 100%, 100% ✅ (borderline) | 100% ✅ | 100% ✅ |
| **Gender** four-fifths ratio / recall gap | 0.96 ✅ / 2.4 pp ✅ | 0.83 ✅ / 4.1 pp ✅ | 0.88 ✅ / 2.2 pp ✅ |
| **Age** four-fifths ratio / recall gap | **0.59 ❌ / 17.2 pp ❌** | **0.64 ❌ / 21.6 pp ❌** | **0.56 ❌ / 17.8 pp ❌** |
| API / licence cost | $0 (local) | $0 (local) | $0 (local) |

**Why 10 items and a validation set:** ten items cannot measure PR-AUC or Precision@10%, which are the thresholds set in Topic 2. The same models were therefore also measured on the full validation split. The 10 items are used to **diagnose failures**; the validation metrics are used for **acceptance**.

**Is XGBoost's lead real?** (1,000 bootstrap resamples of the validation split, Observed)

| Comparison | PR-AUC difference (95% interval) | Precision@10% difference (95% interval) |
|---|---|---|
| C minus A | +0.021 (+0.007 to +0.035) → **clear** | +0.018 (−0.002 to +0.036) → **not clear** |
| C minus B | +0.036 (+0.020 to +0.052) → **clear** | +0.012 (−0.005 to +0.028) → **not clear** |

### 6.4 Failure analysis

| Observed failure | Items / evidence | Likely cause | Smallest next intervention |
|---|---|---|---|
| All three miss 5 of 6 promoted items | E01, E02, E07, E09, E10 | Most promoted employees have average recorded signals; the model cannot see the real reason. This copy of the data lacks the `KPIs_met >80%` column from the original challenge (Topic 3). **Data/feature gap**, not a model gap. | Review Topic 3/4 evidence; document as a dataset limit. A stronger model will not recover missing information. |
| Heavy reliance on training score | Top driver in 7 of 10 XGBoost item explanations, and first in the global top 5 for all three candidates | Training scores use different scales by department (means 50.2–84.6, Topic 4) | Test a within-department standardised training score (Topic 4 action). |
| **Age fairness fails for every candidate** | Age ratio 0.56–0.64; historical labels on the same employees: **0.68** | The pattern comes from the historical labels, and the models make it **wider**. `length_of_service` pulled down the older employee in E09 (−0.42 in XGBoost), so it acts as an age proxy. | Fairness intervention and re-test (Section 8). Changing the model alone does not fix it, because all three fail. |
| Random Forest explanations are slow | 144.9 s for 822 employees | TreeSHAP cost grows with tree depth and number of trees | Prefer A or C for FR5. |

**Evaluation limits:** one validation split; 10 items are selection evidence, not proof of general performance; timings were measured on one laptop; no tuning was done; results describe a past, undated promotion cycle (Topic 4: Timeliness N.V.).

---

## 7. Selected Model and Trade-offs

**Decision: PROVISIONAL — Candidate C, XGBoost 3.4.1, local Python, for integration work only. Fallback: Candidate A, Logistic Regression.**

| Why XGBoost | Evidence |
|---|---|
| Best PR-AUC, and the lead is clear | +0.021 vs A and +0.036 vs B, both with 95% intervals above 0 |
| Fast, complete and stable explanations (FR5, NFR2) | 0.14 s for the whole top 10%; 100% coverage; 100% top-5 overlap |
| Fast scoring (NFR4) | 0.021 s for 8,221 employees |

**Accepted trade-offs:** one extra library compared with A; a smaller Precision@10% advantage than the PR-AUC advantage (the interval includes 0); and the lowest age ratio of the three (0.56). Random Forest was not chosen because its explanations were over 1,000× slower than XGBoost's (144.9 s vs 0.14 s) and its PR-AUC was the lowest.

**Why only provisional:** all three candidates fail RAI1 for age (ratio < 0.80 and recall gap > 10 pp). Under the Topic 4 report, this triggers a re-review. The model is selected for **integration and fairness work only**, not for any user-facing ranking. Model selection is not acceptance of the complete system.

---

## 8. Adaptation / Intervention Decision

| Option | Decision | Reason |
|---|---|---|
| Prompting / guardrails | N/A for the model | Not an LLM. The RAI3 notice is added at the interface in Topic 6. |
| RAG | Not needed | The task uses no external or changing knowledge. |
| Fine-tuning / PEFT / LoRA | Not applicable | No pretrained weights. Would not fix a fairness gap that comes from the labels. |
| **Task-specific interventions (Topic 6)** | **Planned** | 1) Test a within-department standardised training score. 2) Measure the effect of `length_of_service` as an age proxy and test mitigation (for example, sample reweighting in training) **without** using age as an input. 3) Light tuning with cross-validation on the training split only. 4) Re-run the same 10 items and the validation fairness audit after each change. 5) Keep the age audit and a human-review flag on every ranked list. |

---

## 9. Revisit / Swap Triggers

| Trigger | Action |
|---|---|
| After the interventions, the age ratio is still < 0.80 or the recall gap is > 10 pp | Keep status PROVISIONAL / HOLD for user-facing use; report it to the lecturer; consider a different fairness method |
| PR-AUC < 0.35 or Precision@10% < 0.25 on the final test split (Topic 8) | Re-open the selection; compare with the fallback (A) |
| Logistic Regression matches XGBoost after the interventions | Swap to A: simpler and easier to explain |
| Explanation top-5 overlap < 80% | Investigate before integration |
| New data version (hash change), licence/consent information found, or any plan to use real employee data | New Topic 4 review before any use |
| Library update that changes results | Re-run the notebook; pin the versions in `requirements.txt` |

---

## 10. Decision Version

| Field | Value |
|---|---|
| MSDR version | 1.1 (1.0: 10 December 2026) |
| Date | 15 December 2026 |
| Change in 1.1 | Re-run on the student's laptop. The 10-item runner now turns empty item values into proper missing values, so item E06 (no education value) is treated as "Missing" on every pandas version. Metrics, fairness and item scores did not change; timings were updated. |
| Owner | Nik Muhammad Muqri Hazim Bin Nik Nor Ahmarizam (A24AI0071) |
| Models tested | scikit-learn 1.9.1 `LogisticRegression`, `RandomForestClassifier`; xgboost 3.4.1 `XGBClassifier`; shap 0.54.1 |
| Data | `data/pipeline_v1/tabular/prepared_table.csv`, SHA-256 `1dd337e5…`; split `evaluation/week5_split_ids.csv` |
| Evidence | `notebooks/week5_model_selection.ipynb`; `evaluation/week5_private_eval.json`, `week5_evaluation_results.csv`, `week5_summary.json`, `week5_fairness_validation.csv`, `week5_bootstrap_differences.json`, `week5_run_config.json` |
| Reviewer | Dr. Fiza Binti Abdul Rahim (course lecturer) — review pending |
