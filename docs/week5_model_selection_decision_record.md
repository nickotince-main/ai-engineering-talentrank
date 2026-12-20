# Week 5 — Model Selection Decision Record (MSDR): TalentRank

**Project:** TalentRank — Explainable Machine Learning for Employee Promotion Prediction and Ranking  
**Student:** Nik Muhammad Muqri Hazim Bin Nik Nor Ahmarizam (A24AI0071) · SAIA3113 AI Engineering  
**Version:** 2.1 · 20 December 2026 · **Decision status:** **PROVISIONAL** — LightGBM (Light Gradient Boosting Machine) selected for integration and fairness work only  
**Evidence:** `notebooks/week5_model_selection.ipynb` (all numbers below come from it), the `evaluation/` folder (results files), `docs/week4_data_quality_report.md`  
**Labels:** **Observed** = measured in this run · **Inferred risk** = a likely result that is not proven · **N.V.** = Not Verified · **Not Tested** = not run, with a reason

### Abbreviations used in this record

| Short form | Full name |
|---|---|
| HR | Human Resources |
| FR / NFR | Functional Requirement / Non-Functional Requirement (from Topic 2) |
| RAI | Responsible Artificial Intelligence requirement (from Topic 2) |
| PR-AUC | Precision-Recall Area Under the Curve |
| ROC-AUC | Receiver Operating Characteristic Area Under the Curve |
| Precision@10% | Precision at the top 10%: the share of employees in the top 10% of the list who were really promoted |
| Lift@10% | Lift at the top 10%: Precision@10% divided by the overall promotion rate |
| Recall@10% | Recall at the top 10%: the share of all promoted employees that appear in the top 10% |
| pp | percentage points |
| SHAP | SHapley Additive exPlanations (the explanation method) |
| API | Application Programming Interface |
| LLM | Large Language Model |
| CPU | Central Processing Unit |
| TCO | Total Cost of Ownership |
| CSV | Comma-Separated Values (file format) |
| SHA-256 | Secure Hash Algorithm, 256-bit (a file fingerprint) |
| XGBoost | Extreme Gradient Boosting |
| LightGBM | Light Gradient Boosting Machine |
| CatBoost | Categorical Boosting |

---

## 1. Decision Context and Traceability

| Field | Evidence |
|---|---|
| **Task** | Tabular binary classification. The model gives a probability for each employee. Employees are then ranked by this probability, and each employee gets an explanation. Pathway B (CSV file). Companion notebook Route C (task-specific machine learning). |
| **Users** | HR Talent Management Specialists and top management. The output is decision support only. It does not make promotion decisions. |
| **Requirements traced** | FR3 (give a probability), FR4 (rank), FR5 (explain each ranked employee), NFR1 (PR-AUC at least 0.35, ROC-AUC at least 0.75), NFR2 (100% of the top 10% explained; top-5 feature overlap at least 80%), NFR4 (score and rank in 10 seconds or less), NFR5 (Precision@10% at least 0.25, Lift@10% at least 3.0), RAI1 (no gender or age inputs; four-fifths ratio at least 0.80; recall gap 10 pp or less), RAI2 (no data sent outside the computer). |
| **Architecture constraint** | Version 1 architecture (Topic 2): Machine Learning Model, then Employee Ranking, then Prediction Explainability, with Responsible AI Controls. So the model must give a probability **and** support an explanation for each employee. |
| **Topic 3 output** | `data/pipeline_v1/tabular/prepared_table.csv`, SHA-256 `1dd337e5…`. This matches `data/pipeline_v1/tabular/pipeline_manifest.json`. The notebook checks this fingerprint and stops if it does not match. |
| **Topic 4 gate** | **GO WITH CONDITIONS**: academic model development on this dataset only. Conditions: (1) gender and age are for audit only; (2) missing values are handled inside training; (3) a fairness audit comes with every result; (4) PR-AUC and Precision@10% are used, not accuracy; (5) decision support only. Re-review trigger: a four-fifths ratio below 0.80 on model outputs. |
| **How the gate was respected** | All five conditions were applied in the notebook (Cells 3, 6, 9 and 11). Everything ran on the student's laptop. No data was sent to any outside service. |

---

## 2. Build / Buy / Adopt / Adapt Position

We keep three questions separate. **Capability:** a probability for each employee record, plus an explanation. **Access:** free Python libraries that run on the laptop. **Adaptation:** none at this stage.

| Path | Decision | Reason |
|---|---|---|
| **Build (lightweight)** | **Selected** | No existing model is trained for this dataset's promotion label, so we must train a small model for this task. The selected model trains in under 1 second on a laptop CPU. It costs nothing, and all data stays on the laptop. This is the simplest path that meets the requirements. |
| **Buy / consume** (a hosted LLM API or a hosted automated machine learning service) | **Excluded** | Employee records would be sent to an outside company. This breaks RAI2. It would also cost money, and an LLM is not needed for a yes/no prediction on a table. |
| **Adopt** (a pretrained tabular foundation model, for example TabPFN, the Tabular Prior-data Fitted Network) | **Excluded** | On a CPU it can use only 5,000 training rows (older versions: 1,000). Our training split has 38,365 rows. Its hosted version would send data off the laptop (RAI2). The newer model weights (TabPFN-2.5 and later) also have non-commercial licences [S04]. |
| **Adapt** (fine-tuning, including Parameter-Efficient Fine-Tuning and Low-Rank Adaptation) | **Not applicable** | The selected path has no pretrained weights to adapt. Fine-tuning would also not fix the fairness gap, because the gap comes from the historical labels (Section 6.5). |

---

## 3. Candidate Evidence

Version 1 (10 December 2026) tested three candidates (A to C). After lecturer feedback, version 2 (16 December 2026) added four more (D to G). All sources were checked on the date each candidate was added.

| ID | Candidate | Exact version | Developer and licence | Access path | Test status |
|---|---|---|---|---|---|
| **A** | Logistic Regression (`LogisticRegression`) | scikit-learn **1.9.1** | scikit-learn developers, BSD 3-Clause licence [S01] | Local Python (VS Code, Jupyter) | **Tested** |
| **B** | Random Forest (`RandomForestClassifier`) | scikit-learn **1.9.1** | scikit-learn developers, BSD 3-Clause [S01] | Local Python | **Tested** |
| **C** | XGBoost (`XGBClassifier`) | xgboost **3.4.1** | XGBoost developers, Apache 2.0 licence [S02] | Local Python | **Tested** |
| **D** | Histogram Gradient Boosting (`HistGradientBoostingClassifier`) | scikit-learn **1.9.1** | scikit-learn developers, BSD 3-Clause [S01] | Local Python | **Tested** |
| **E** | LightGBM (`LGBMClassifier`) | lightgbm **4.7.0** | Microsoft, MIT licence [S07] | Local Python | **Tested** |
| **F** | CatBoost (`CatBoostClassifier`) | catboost **1.2.10** | Yandex, Apache 2.0 licence [S08] | Local Python | **Tested** |
| **G** | Explainable Boosting Machine (`ExplainableBoostingClassifier`) | interpret-core **0.7.8** | InterpretML (Microsoft), MIT licence [S09] | Local Python | **Tested** |
| — | Explanation library for A to F | shap **0.54.1** | SHAP developers, MIT licence [S03] | Local Python | Used for FR5 |

| Evidence ID | Source | Used for |
|---|---|---|
| S01 | scikit-learn on the Python Package Index (https://pypi.org/project/scikit-learn/) and release notes (https://scikit-learn.org/stable/whats_new/v1.9.html) | Identity, version, licence |
| S02 | XGBoost on the Python Package Index (https://pypi.org/project/xgboost/) and release notes (https://xgboost.readthedocs.io/en/stable/changes/) | Identity, version, licence |
| S03 | SHAP release notes (https://shap.readthedocs.io/en/latest/release_notes.html) | Explanation support, licence |
| S04 | TabPFN on the Python Package Index (https://pypi.org/project/tabpfn/) and Prior Labs model documents (https://docs.priorlabs.ai/models) | Row limits, weight licences, hosted version |
| S05 | `docs/week4_data_quality_report.md` | Gate, conditions, re-review triggers |
| S06 | `evaluation/week5_summary.json`, `week5_evaluation_results.csv`, `week5_fairness_validation.csv`, `week5_bootstrap_differences.json`, `week5_run_config.json` | Measured results |
| S07 | LightGBM on the Python Package Index (https://pypi.org/project/lightgbm/) | Identity, version, licence |
| S08 | CatBoost on the Python Package Index (https://pypi.org/project/catboost/) | Identity, version, licence |
| S09 | interpret-core on the Python Package Index (https://pypi.org/project/interpret-core/) and InterpretML (https://github.com/interpretml/interpret) | Identity, version, licence |

---

## 4. Seven-Axis Comparison

Three axes are the **same for all seven candidates**:

- **Privacy:** everything runs on the laptop, and no data leaves it [S06].
- **Control:** full control, because each library is local, its version is fixed in `requirements.txt`, and every run uses seed 42.
- **Cost:** no licence or API cost. The TCO for hardware and electricity is N.V.

The other four axes are compared below. All numbers are Observed [S06].

| Candidate | Lineage and licence | Performance (PR-AUC / Precision@10%) | Functionality | Engineering effort |
|---|---|---|---|---|
| A. Logistic Regression | Open source, BSD 3-Clause | 0.537 / 0.421 | Probability; exact linear SHAP explanations | Lowest: simplest model. Trains in 0.42 seconds |
| B. Random Forest | Open source, BSD 3-Clause | 0.522 / 0.428 | Probability; tree SHAP explanations | Medium: explanations are very slow (0.17 seconds per employee) |
| C. XGBoost | Open source, Apache 2.0 | 0.558 / 0.439 | Probability; tree SHAP explanations | Medium: one extra library. Trains in 1.05 seconds |
| D. Histogram Gradient Boosting | Open source, BSD 3-Clause | 0.559 / 0.444 | Probability; tree SHAP explanations | Low: no extra library. Trains in 1.25 seconds |
| E. LightGBM | Open source, MIT | 0.559 / 0.439 | Probability; tree SHAP explanations | Medium: one extra library. Fastest training (0.21 seconds) |
| F. CatBoost | Open source, Apache 2.0 | 0.566 / 0.442 | Probability; tree SHAP explanations | Medium: one extra library. Slower training (6.15 seconds) |
| G. Explainable Boosting Machine | Open source, MIT | 0.548 / 0.442 | Probability; built-in exact explanation (no SHAP needed) | Medium: one extra library. Slowest training (19.11 seconds) |

**Public benchmarks:** the common public leaderboards (Hugging Face, Artificial Analysis, Arena, and HELM, the Holistic Evaluation of Language Models) compare LLMs. They do not compare classifiers on this promotion dataset. There is no public benchmark for our task, so the decision uses our private evaluation. The three promotion studies in the proposal used the same dataset, but we cannot compare with them directly, for two reasons:

- they report accuracy, using different data splits;
- they use gender and age as inputs.

---

## 5. Hard-Filter Results

| ID | Hard rule | Source | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|---|---|
| H1 | All processing on the laptop; no outside transfer | RAI2 | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| H2 | Gives a probability for table data **and** supports an explanation for each employee | FR3, FR5 | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| H3 | Free licence that allows academic use; nothing to buy | Lab access rule | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| H4 | Can run without gender and age as inputs | RAI1 | Pass | Pass | Pass | Pass | Pass | Pass | Pass |
| H5 | Scores and ranks the validation set in 10 seconds or less | NFR4 | Pending, then Pass | Pending, then Pass | Pending, then Pass | Pending, then Pass | Pending, then Pass | Pending, then Pass | Pending, then Pass |
| **Outcome** | | | **Eligible** | **Eligible** | **Eligible** | **Eligible** | **Eligible** | **Eligible** | **Eligible** |

**Rejected routes:**

- hosted API (fails H1 and H3);
- TabPFN on the laptop (cannot train on 38,365 rows with a CPU);
- TabPFN hosted (fails H1).

H5 and the quality thresholds needed a measurement, so they were marked *Pending* before the run, not Pass.

**Soft priorities:**

- S1: higher PR-AUC and Precision@10% (NFR1, NFR5).
- S2: better fairness (RAI1).
- S3: faster explanations and less engineering effort (FR5).
- S4: more stable explanations (NFR2).

---

## 6. Private Mini Evaluation

### 6.1 Set-up (the same for every candidate)

| Item | Setting |
|---|---|
| **Split** | Stratified 70 / 15 / 15 with seed 42: 38,365 training rows, 8,221 validation rows and 8,222 test rows (`evaluation/week5_split_ids.csv`). **The test split was not scored.** NFR1 keeps it for one final evaluation in Topic 8. |
| **Inputs** | The same 9 features for every candidate. Gender, age and employee ID are never inputs. |
| **Preprocessing** | The same for every candidate, and fitted on training data only. Numbers: missing values filled with the median, a missing-value flag is added, then the values are scaled. Categories: missing values become a "Missing" category, then one-hot encoding (Topic 4 condition 2). |
| **Settings** | No tuning, so the comparison is about the model type and not about tuning effort. Most new candidates (D to G) use library default settings. Random Forest uses 200 trees and a minimum leaf size of 10, so its explanations finish in a practical time. The Explainable Boosting Machine uses no interaction terms, so its explanation is a simple sum of one score per feature. CatBoost can read text columns directly, but here it gets the same one-hot input as the others, to keep the test fair. |
| **Environment** | Python 3.12.10, Windows 11, Intel laptop CPU, VS Code. A second run on a Linux machine (Python 3.13) gave the same split, metrics, fairness results and item scores. Only the timings were different. |
| **Latency boundary** | One prediction call for one employee, including preprocessing, after one warm-up call. Training time is recorded separately. |

### 6.2 The item sets

**Main set: 10 items** (`evaluation/week5_private_eval.json`, version 1.0, unchanged). This is the official lab set. The items were drawn from the **validation** split by fixed rules on labels and attributes. The rules were written into the file **before** any model was trained.

| Category | Items | Why it is included |
|---|---|---|
| Normal promoted / not promoted | E01 to E04 | Ordinary cases |
| Missing rating (staff with one year of service) | E05, E06 | Edge case: 4,124 missing ratings (Topic 4) |
| Small department (Legal) | E07, E08 | Risk: only 53 promoted examples in Legal |
| Older age band (50 to 60) | E09 | Fairness check: age is not an input |
| Missing training score | E10 | Edge case: training score is missing in some departments |

**Extra set: 20 items** (`evaluation/week5_private_eval_extra.json`, added in version 2). Ten items are too few to show a difference between models. So we added 9 promoted and 11 not-promoted employees, picked at random (seed 42) from the validation split, not including the 10 main employees. With the main set, this makes **30 items: 15 promoted and 15 not promoted**. No model output was used to pick them.

**Ground truth:** `is_promoted` in the audited Topic 3 file.

**Two scores for each item (both rules fixed before the version 2 run):**

- **Pass/fail score (version 1 rule, unchanged).** The item scores 1 when the model puts the employee on the correct side of its own top-10% cut-off. That means a promoted employee is inside the top 10%, and a not-promoted employee is outside it. Otherwise the item scores 0. This matches how HR will use the list (NFR5).
- **Rank score (new, from 0 to 1).** It shows how close the model put the employee to the correct end of the list. For a promoted employee, rank 1 scores 1.0 and the last rank scores 0.0. For a not-promoted employee, it is the other way round. For example, a promoted employee at rank 864 out of 8,221 scores about 0.90 instead of 0.

**Expected pass/fail score (new).** We use each model's results on all 8,221 validation employees to calculate the score it *should* get on these items, on average. This tells us whether the real item score is normal or a warning sign.

### 6.3 Results on the validation split (8,221 employees)

| Candidate | PR-AUC (target 0.35 or more) | ROC-AUC (target 0.75 or more) | Precision@10% (target 0.25 or more) | Lift@10% (target 3.0 or more) | Recall@10% |
|---|---|---|---|---|---|
| A. Logistic Regression | 0.537 Pass | 0.802 Pass | 0.421 Pass | 4.94 Pass | 0.494 |
| B. Random Forest | 0.522 Pass | 0.819 Pass | 0.428 Pass | 5.03 Pass | 0.503 |
| C. XGBoost | 0.558 Pass | 0.814 Pass | 0.439 Pass | 5.16 Pass | 0.516 |
| D. Histogram Gradient Boosting | 0.559 Pass | **0.819** Pass | **0.444** Pass | **5.21** Pass | **0.521** |
| **E. LightGBM** | **0.559 Pass** | **0.818 Pass** | **0.439 Pass** | **5.16 Pass** | **0.516** |
| F. CatBoost | **0.566** Pass | 0.819 Pass | 0.442 Pass | 5.19 Pass | 0.519 |
| G. Explainable Boosting Machine | 0.548 Pass | 0.810 Pass | 0.442 Pass | 5.19 Pass | 0.519 |

All seven candidates pass every quality threshold from Topic 2.

### 6.4 Results on the items, speed, explanations and fairness

**Item results** (planned 10 or 30, attempted, completed and scored for every candidate; 0 errors):

| Candidate | Main 10: pass/fail (expected) | Main 10: rank score | All 30: pass/fail (expected) | All 30: rank score |
|---|---|---|---|---|
| A. Logistic Regression | 5 (6.71) | 5.60 | 21 (21.46) | 18.52 |
| B. Random Forest | 5 (6.77) | 6.22 | 21 (21.61) | 19.80 |
| C. XGBoost | 5 (6.85) | 5.22 | 21 (21.82) | 18.85 |
| D. Histogram Gradient Boosting | 5 (6.89) | 6.09 | 21 (21.91) | 19.08 |
| **E. LightGBM** | **5 (6.85)** | **5.77** | **21 (21.82)** | **18.73** |
| F. CatBoost | 5 (6.87) | 5.27 | 21 (21.86) | 18.69 |
| G. Explainable Boosting Machine | 5 (6.87) | 5.47 | 21 (21.86) | 18.24 |

**Speed and explanations** (Observed on the student's laptop):

| Candidate | Training time | One-employee latency (median) | Score and rank 8,221 employees (target 10 seconds or less) | Explain top 10% (822 employees) | Explanation coverage (target 100%) | Top-5 feature overlap, 3 resamples (target 80% or more) |
|---|---|---|---|---|---|---|
| A. Logistic Regression | 0.42 s | 0.004 s | 0.012 s Pass | 0.007 s | 100% Pass | 80%, 100%, 100% Pass (borderline) |
| B. Random Forest | 1.60 s | 0.032 s | 0.059 s Pass | **142.3 s** | 100% Pass | 100%, 100%, 100% Pass |
| C. XGBoost | 1.05 s | 0.006 s | 0.022 s Pass | 0.16 s | 100% Pass | 100%, 100%, 100% Pass |
| D. Histogram Gradient Boosting | 1.25 s | 0.007 s | 0.024 s Pass | 0.67 s | 100% Pass | 80%, 80%, 100% Pass (borderline) |
| **E. LightGBM** | **0.21 s** | **0.006 s** | **0.020 s Pass** | **0.11 s** | **100% Pass** | **100%, 80%, 100% Pass (borderline)** |
| F. CatBoost | 6.15 s | 0.005 s | 0.019 s Pass | 0.70 s | 100% Pass | 100%, 100%, 100% Pass |
| G. Explainable Boosting Machine | 19.11 s | 0.004 s | 0.016 s Pass | 0.02 s | 100% Pass | 100%, 100%, 100% Pass |

(s = seconds)

**Fairness of each top-10% list** (four-fifths ratio target 0.80 or more; recall gap target 10 pp or less):

| Candidate | Gender ratio | Gender recall gap | Age ratio | Age recall gap |
|---|---|---|---|---|
| A. Logistic Regression | 0.96 Pass | 2.4 pp Pass | 0.59 Fail | 17.2 pp Fail |
| B. Random Forest | 0.83 Pass | 4.1 pp Pass | 0.64 Fail | 21.6 pp Fail |
| C. XGBoost | 0.88 Pass | 2.2 pp Pass | 0.56 Fail | 17.8 pp Fail |
| D. Histogram Gradient Boosting | 0.87 Pass | 2.6 pp Pass | 0.58 Fail | 12.9 pp Fail |
| **E. LightGBM** | **0.84 Pass** | **3.5 pp Pass** | **0.64 Fail** | **12.7 pp Fail (smallest gap)** |
| F. CatBoost | 0.89 Pass | 1.7 pp Pass | **0.50 Fail (worst)** | 18.3 pp Fail |
| G. Explainable Boosting Machine | 0.92 Pass | 0.4 pp Pass | 0.65 Fail | 19.4 pp Fail |
| Historical labels (same employees) | 0.83 | — | 0.68 | — |

**Is the leader really better?** We used 1,000 bootstrap resamples of the validation split (Observed). If the 95% interval of a difference includes 0, the two models are **not clearly different**.

| Comparison | PR-AUC difference (95% interval) | Precision@10% difference (95% interval) |
|---|---|---|
| CatBoost minus **LightGBM** | +0.007 (−0.001 to +0.014): **not clear** | +0.002 (−0.010 to +0.016): not clear |
| CatBoost minus Histogram Gradient Boosting | +0.007 (+0.000 to +0.015): clear, but very small | −0.001 (−0.012 to +0.012): not clear |
| CatBoost minus XGBoost | +0.008 (+0.001 to +0.015): clear, but very small | +0.003 (−0.010 to +0.016): not clear |
| CatBoost minus Explainable Boosting Machine | +0.018 (+0.004 to +0.032): clear | +0.001 (−0.016 to +0.019): not clear |
| CatBoost minus Logistic Regression | +0.029 (+0.015 to +0.044): clear | +0.022 (+0.002 to +0.041): clear |
| CatBoost minus Random Forest | +0.044 (+0.029 to +0.059): clear | +0.015 (−0.002 to +0.033): not clear |

The three version 1 comparisons are kept in `week5_bootstrap_differences.json` and did not change. For example, XGBoost minus Logistic Regression = +0.021 (+0.007 to +0.035).

### 6.5 Failure analysis

| Observed failure | Items or evidence | Likely cause | Smallest next step |
|---|---|---|---|
| **Every model gets the same pass/fail score** (5 of 10, and 21 of 30). All seven models give the same answer on all 30 items. | Expected scores are 6.71 to 6.89 out of 10 and 21.46 to 21.91 out of 30 | Their Recall@10% values are very close (0.494 to 0.521). So their expected scores differ by less than 0.2 items out of 10, and less than 0.5 items out of 30. The real scores are close to the expected scores, so the models behave normally. | Use the items to **find failures**, and the 8,221-employee validation split to **choose** a model. Report the rank score as well. |
| Promoted employees are often missed | Main set: 1 of 6 promoted found (17%). Extra random set: 5 of 9 found (56%). Not-promoted employees: 100% correct in both sets. | Most promoted employees in the main set have average recorded signals, so the models cannot see why they were promoted. This copy of the data does not have the "Key Performance Indicators met above 80%" column from the original challenge (Topic 3). This is a **data gap**, not a model gap. | Record it as a dataset limit. A stronger model cannot recover information that is not in the data. |
| Heavy use of the training score | `avg_training_score` is the top feature for all seven models. It is the top driver in 5 of the 10 main items for LightGBM (and in 5 to 9 items for the others). | Training scores use different scales in different departments (department means 50.2 to 84.6, Topic 4) | Test a training score standardised within each department (Topic 6). |
| **Age fairness fails for every model** | Age ratio 0.50 to 0.65 for all seven; historical labels on the same employees: **0.68** | The pattern comes from the historical labels, and all seven models make it **wider** (every model ratio is below 0.68). In XGBoost, `length_of_service` pulled down the older employee in E09 (−0.42), so it can act as a stand-in for age. | Fairness work and a re-test in Topic 6 (Section 8). Changing the model type alone does not fix it, because all seven fail. |
| Random Forest explanations are slow | 142.3 seconds for 822 employees, against 0.11 seconds for LightGBM | Tree SHAP takes longer when there are more and deeper trees | Do not use Random Forest for FR5. |

**Evaluation limits:**

- There is only one validation split.
- The items are evidence for selection, not proof of general performance.
- Timings were measured on one laptop.
- No tuning was done.
- The tie-break rule in Section 7 was written after the version 2 results were seen.
- The data describes a past promotion cycle with no date (Topic 4: Timeliness N.V.).

---

## 7. Selected Model and Trade-offs

**Decision: PROVISIONAL. Candidate E, LightGBM 4.7.0, local Python, for integration and fairness work only. Fallback: Candidate A, Logistic Regression.**

**Selection rule:**

1. Keep only candidates that pass every hard filter and every quality threshold. All seven pass.
2. Find the candidate with the highest PR-AUC, the main quality measure from Topic 2. This is CatBoost (0.566).
3. Keep the candidates whose PR-AUC is **not clearly lower** than the leader's in the bootstrap test. Only CatBoost and LightGBM remain. All the others are clearly lower, even if only a little.
4. Between the remaining candidates, choose the **fairer** one (RAI1).

**Note on honesty:** we wrote step 4 after the version 2 results were seen. We chose this rule because fairness is a project requirement (RAI1), and it is the only requirement that every model fails.

| Why LightGBM | Evidence |
|---|---|
| Quality is tied with the best model | PR-AUC 0.559 against CatBoost's 0.566. The difference is not clear (interval −0.001 to +0.014). Precision@10% 0.439 against 0.442, also not clear. |
| Fairest of the two tied models | Age ratio 0.64 against 0.50 for CatBoost. Age recall gap 12.7 pp against 18.3 pp. LightGBM has the smallest age recall gap of all seven models. |
| Fast explanations and scoring (FR5, NFR4) | 0.11 seconds to explain the whole top 10%, with 100% coverage. 0.020 seconds to score and rank 8,221 employees. |
| Fastest training | 0.21 seconds. This helps the many re-runs planned for the fairness work after Topic 6. |

**Accepted trade-offs:**

- LightGBM needs one extra library, compared with Logistic Regression.
- Its explanations are less stable than CatBoost's or XGBoost's. The lowest top-5 overlap is 80%, which passes NFR2 but only just. We will watch it in the fairness work after Topic 6.
- Its PR-AUC is 0.007 lower than CatBoost's. This difference is not clear.

**Why not the others:**

| Candidate | Reason |
|---|---|
| CatBoost | Worst age fairness of all seven (ratio 0.50), and slower training (6.15 seconds). |
| XGBoost (the version 1 choice) | PR-AUC clearly lower than the leader's, and the second-worst age ratio (0.56). |
| Histogram Gradient Boosting | PR-AUC clearly (but only a little) lower than the leader's, and less stable explanations. |
| Explainable Boosting Machine | PR-AUC clearly lower, the second-largest age recall gap (19.4 pp), and the slowest training. |
| Random Forest | Lowest PR-AUC, largest age recall gap (21.6 pp), and explanations over 1,000 times slower than LightGBM's. |

**Why only provisional:** all seven candidates fail RAI1 for age (ratio below 0.80 and recall gap above 10 pp). Under the Topic 4 report, this is a re-review trigger. So the model is chosen for **integration and fairness work only**, not for any ranking that users will see. Choosing a model does not mean the whole system is accepted.

---

## 8. Adaptation / Intervention Decision

| Option | Decision | Reason |
|---|---|---|
| Prompting and guardrails | Prompting: not applicable. Guardrails: **done in Topic 6** | The model is not an LLM, so there are no prompts. Topic 6 added input and output guardrails, a structured output and the RAI3 notice to every result (`docs/week6_integration_report.md`). |
| RAG (Retrieval-Augmented Generation) | Not needed | The task does not use outside or changing knowledge. |
| Fine-tuning (including Parameter-Efficient Fine-Tuning and Low-Rank Adaptation) | Not applicable | There are no pretrained weights. It would also not fix a fairness gap that comes from the labels. |
| **Task-specific interventions (moved from Topic 6 to the next milestone)** | **Planned** | The Topic 6 lab is about integration, and it says not to change the model without a strong reason. So this model-level work was moved to the next milestone, before the final evaluation in Topic 8. Topic 6 added a fairness warning in the notice and review flags on every result. Planned work: 1) Test a training score standardised within each department. 2) Measure how much `length_of_service` acts as a stand-in for age, and test a fix (for example, giving different weights to training rows) **without** using age as an input. 3) Light tuning with cross-validation on the training split only. 4) Re-run the same 30 items and the validation fairness audit after each change. 5) Keep the age audit and a human-review flag on every ranked list. |

---

## 9. Revisit / Swap Triggers

| Trigger | Action |
|---|---|
| After the fairness changes (next milestone), the age ratio is still below 0.80 or the age recall gap is above 10 pp | Keep the status as PROVISIONAL (on hold for user-facing use). Report it to the lecturer. Try a different fairness method. |
| PR-AUC below 0.35 or Precision@10% below 0.25 on the final test split (Topic 8) | Re-open the selection. Compare with the fallback (Logistic Regression). |
| Another candidate becomes clearly fairer with no clear quality loss after the fairness changes | Swap to that candidate, and record the change in a new version of this record. |
| Logistic Regression matches LightGBM after the changes | Swap to Logistic Regression, because it is simpler and easier to explain. |
| Explanation top-5 overlap falls below 80% | Investigate before integration. |
| A new data version (fingerprint change), licence or consent information is found, or there is any plan to use real employee data | A new Topic 4 review before any use. |
| A library update changes the results | Re-run the notebook and fix the versions in `requirements.txt`. |

---

## 10. Decision Version

| Field | Value |
|---|---|
| MSDR version | 2.1 (1.0: 10 December 2026; 1.1: 15 December 2026; 2.0: 16 December 2026) |
| Date | 20 December 2026 |
| Change in 1.1 | Re-run on the student's laptop. The item runner now turns empty item values into proper missing values, so item E06 (no education value) is treated as "Missing" with every pandas version. Metrics, fairness results and item scores did not change. |
| Change in 2.0 | Lecturer feedback. Four candidates were added (D to G). A rank score, 20 extra random items and an expected item score were added. The 10 main items and the pass/fail rule did not change, and the results for A, B and C did not change. The provisional choice changed from XGBoost to LightGBM (Section 7). The writing style changed: full names for abbreviations, no emoji, and simpler sentences. |
| Change in 2.1 | Topic 6 note only. The model-level fairness work (Section 8) moved from Topic 6 to the next milestone, because the Topic 6 lab is about integration. Guardrails and the decision-support notice were done in Topic 6. No result, model or decision changed. |
| Owner | Nik Muhammad Muqri Hazim Bin Nik Nor Ahmarizam (A24AI0071) |
| Models tested | scikit-learn 1.9.1 (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`); xgboost 3.4.1; lightgbm 4.7.0; catboost 1.2.10; interpret-core 0.7.8; shap 0.54.1 |
| Data | `data/pipeline_v1/tabular/prepared_table.csv`, SHA-256 `1dd337e5…`; split in `evaluation/week5_split_ids.csv` |
| Evidence | `notebooks/week5_model_selection.ipynb`; `evaluation/week5_private_eval.json`, `week5_private_eval_extra.json`, `week5_evaluation_results.csv`, `week5_summary.json`, `week5_fairness_validation.csv`, `week5_bootstrap_differences.json`, `week5_run_config.json` |
| Reviewer | Dr. Fiza Binti Abdul Rahim (course lecturer). Review pending. |
