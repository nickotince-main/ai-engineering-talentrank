# TalentRank: Explainable Machine Learning for Employee Promotion Prediction and Ranking

> TalentRank predicts historical employee promotion outcomes, ranks employees by predicted probability and explains each ranking, giving HR Talent Management Specialists and top management additional information for human review. It does not make promotion decisions.

**Course:** SAIA 3113 AI Engineering, Faculty of Artificial Intelligence, Universiti Teknologi Malaysia

## Problem Statement

In many organisations, promotion decisions depend mainly on supervisors' judgements, and finding the employees who qualify takes more time and effort as the organisation grows. Machine learning can learn patterns from historical HR records and apply them consistently to every employee. However, a prediction alone does not show HR which recorded factors drove it, and an unchecked model may repeat past bias. TalentRank combines prediction, ranking, explanation and a fairness check in one decision-support workflow.

## Evidence of the Problem

- The current promotion process in most organisations depends on supervisors' judgements, and the larger the company, the more time and effort it takes to identify qualified employees manually. Source: Alqahtani & Almaleh (2022), DSIT 2022, IEEE. https://doi.org/10.1109/DSIT55514.2022.9943959
- AI used for decisions that affect promotion is high-risk under the EU AI Act (Annex III, point 4), which requires transparency, human oversight and bias control. Source: https://ai-act-service-desk.ec.europa.eu/en/node/464

## Initial Related Work / Existing Approaches

- **Alqahtani & Almaleh (2022):** seven classifiers with SMOTE; Gradient Boosting performs best (AUC 79.28%). https://doi.org/10.1109/DSIT55514.2022.9943959 *Limitation:* classification only, with no ranked list or individual explanations. Gender is among the top features, yet no fairness test is done.
- **Bhattacharya et al. (2023):** SMOTE-ENN, XGBoost (95% accuracy), SHAP and LIME. https://doi.org/10.1109/ICACTA58201.2023.10393141 *Limitation:* judged by accuracy; resampling is reported on the whole dataset; SHAP features are presented as the organisation's real reasons; no fairness check; no ranking.
- **Benabou & Touhami (2026):** eight models, SMOTE only inside training folds; Random Forest performs best (96.21% accuracy). https://doi.org/10.4995/ijpme.2026.23364 *Limitation:* global importance only, with no ranking evaluation and no fairness audit (both listed as future work).
- **Bitkuri et al. (2025):** review of ML ranking systems (pointwise, pairwise and listwise; ranking metrics; fairness in hiring). https://doi.org/10.47991/2996-4954/JCETAI-119 *Limitation:* not applied to HR promotion data.

Full list: [docs/references.md](docs/references.md)

## Engineering Gap / Limitation

Studies on this dataset report 94–96% accuracy, only slightly better than the 91.5% from always predicting "not promoted". None evaluates the ranked list HR would review, checks whether explanations are stable, or audits fairness across employee groups. This is an engineering gap, not a claim of scientific novelty.

## Project Objectives

- **O1:** To investigate employee features associated with historical promotion outcomes in a public HR dataset.
- **O2:** To develop explainable machine learning models that predict historical promotion outcomes, rank employees by predicted probability and explain each ranking.
- **O3:** To evaluate the developed models in terms of predictive performance, ranking quality, explanation stability and fairness across employee groups.

## Target Users

- **HR Talent Management Specialists:** review ranked employees and the features influencing each prediction.
- **Top Management:** obtain additional, explained information when reviewing employees for promotion.

Final promotion decisions remain with HR and top management.

## Data Sources

- **S01: Employees Evaluation for Promotion (Kaggle).** 54,808 records × 13 columns, nine departments. https://www.kaggle.com/datasets/muhammadimran112233/employees-evaluation-for-promotion
- **S02: WNS Analytics Wizard 2018 HR Analytics challenge (Analytics Vidhya).** Original problem statement and variable definitions. https://datahack.analyticsvidhya.com/contest/wns-analytics-hackathon-2018-1/

Data dictionary, checksums and licence status: [data/README.md](data/README.md). The target `is_promoted` means "recommended for promotion" in a past cycle; it does not measure merit or leadership potential.

## Key Design Decisions

- **Ranking:** pointwise. A classifier predicts each employee's promotion probability and the list is sorted by it. It is evaluated at the top 10% (Precision@10% ≥ 0.25, Lift@10% ≥ 3.0).
- **Evaluation:** PR-AUC (≥ 0.35) and Precision@10%, not accuracy, because only 8.52% of employees were promoted.
- **Explanations:** global and individual explanations, with stability checked across 3 bootstrap resamples (top-5 overlap ≥ 80%).
- **Fairness:** gender and age are not model inputs. They are used only to audit the ranked list (four-fifths ratio ≥ 0.80, recall gap ≤ 10 percentage points).
- **Data pipeline:** batch hybrid. The raw CSV is kept unchanged and the prepared table is stored separately. Missing values are kept and handled inside model training.

## Weekly Progress

| Week | Focus | Deliverable | Status |
|---|---|---|---|
| W1 | System map + project scope | [Observation sheet](docs/week1_observation_sheet.md) · [System map](docs/week1_system_map.jpeg) · [Project scope](docs/week1_project_scope.md) | Done |
| W2 | Requirements, evaluation criteria, V1 architecture | [Requirements](docs/week2_requirements.md) · [Evaluation criteria](docs/week2_evaluation_criteria.md) · [Architecture](docs/week2_architecture_v1.png) · [Decisions + traceability](docs/week2_architecture_decisions.md) | Done |
| W3 | V1 data pipeline | [Notebook](notebooks/week3_pipeline.ipynb) · [Data inventory](docs/week3_data_inventory.md) · [Pipeline diagram](docs/week3_pipeline_diagram.png) · [Pipeline decisions](docs/week3_pipeline_decisions.md) | Done |
| W4 | Data quality and bias audit | [Report](docs/week4_data_quality_report.md) ([PDF](docs/week4_data_quality_report.pdf)) · [Checks notebook](notebooks/week4_data_quality_checks.ipynb) | Done: **GO WITH CONDITIONS** |
| W5 | Model selection (build / buy / adopt / adapt) | [MSDR](docs/week5_model_selection_decision_record.md) ([PDF](docs/week5_model_selection_decision_record.pdf)) · [Notebook](notebooks/week5_model_selection.ipynb) · [10 main items](evaluation/week5_private_eval.json) · [20 extra items](evaluation/week5_private_eval_extra.json) · [Results](evaluation/week5_evaluation_results.csv) | Done: **PROVISIONAL, LightGBM** |
| W6 | AI integration: structured output, guardrails, security tests | [Integration report](docs/week6_integration_report.md) ([PDF](docs/week6_integration_report.pdf)) · [Service](src/ai_service.py) · [Notebook](notebooks/week6_ai_integration.ipynb) · [Bundle](config/integration_bundle_v1.json) | Done: **service working and tested** |
| W7+ | Batch ranking, fairness work, formal evaluation | — | Pending |

## Week 4 Quality Gate: GO WITH CONDITIONS

**Scope:** controlled academic model development on this dataset only.

**Evidence:**
- 54,808 records; 4,668 promoted (8.52%) vs 50,140 not promoted (91.48%), a strong class imbalance.
- V1 (valid label) passed on all records; V2 (valid ranges) found one exception, which was reviewed and kept. There are no duplicates, and 20/20 sampled records match the source.
- Promotion rate by department ranges from 5.10% (Legal) to 10.76% (Technology).
- Missing values in `previous_year_rating` (7.52%, all employees with one year of service), `avg_training_score` (4.67%) and `education` (4.40%) are kept and handled during training.

**Conditions:** (1) gender and age are excluded from model inputs and used only for auditing; (2) missing values are handled inside the training pipeline (fitted on the training split only); (3) a fairness audit is reported with every model result; (4) evaluation uses PR-AUC and Precision@10%, not accuracy; (5) rankings remain decision support.

**Unresolved actions:**

| Action | When | Status (20 Dec 2026) |
|---|---|---|
| Fairness controls and audit of the top-10% list by gender and age band (historical age ratio 0.72) | Weeks 5–6 | **Audit done in Week 5** (validation split): gender passes; age **fails** for all seven candidates (ratio 0.50 to 0.65). Topic 6 added a fairness warning and review flags to every result. Model-level fairness work moved to the next milestone (MSDR 2.1, Section 8). |
| Test a within-department standardised training score (department means range from 50.2 to 84.6) | Week 5 | **Not done yet.** Moved to the next milestone, because the Topic 6 lab is about integration (MSDR 2.1, Section 8). |
| Timeliness, licence and consent are **N.V.**; re-review if provenance information is found | Ongoing | Still N.V.; no new provenance information found. |

## Week 5 Model Selection: PROVISIONAL — LightGBM 4.7.0 (local)

**Decision:** build a small model for this task. We use no API (Application Programming Interface), no pretrained model and no fine-tuning. Seven candidates were tested with the same data, preprocessing, split and scoring rules. The test split is kept for Topic 8 and was **not** scored.

Short forms: PR-AUC = Precision-Recall Area Under the Curve; Precision@10% = share of the top 10% who were really promoted; pp = percentage points; LightGBM = Light Gradient Boosting Machine; XGBoost = Extreme Gradient Boosting; CatBoost = Categorical Boosting.

| Candidate | PR-AUC (target 0.35 or more) | Precision@10% (target 0.25 or more) | 10 main items (pass/fail) | Age four-fifths ratio (target 0.80 or more) | Age recall gap (target 10 pp or less) |
|---|---|---|---|---|---|
| A. Logistic Regression | 0.537 | 0.421 | 5 / 10 | 0.59 Fail | 17.2 pp Fail |
| B. Random Forest | 0.522 | 0.428 | 5 / 10 | 0.64 Fail | 21.6 pp Fail |
| C. XGBoost | 0.558 | 0.439 | 5 / 10 | 0.56 Fail | 17.8 pp Fail |
| D. Histogram Gradient Boosting | 0.559 | 0.444 | 5 / 10 | 0.58 Fail | 12.9 pp Fail |
| **E. LightGBM (selected)** | **0.559** | **0.439** | **5 / 10** | **0.64 Fail** | **12.7 pp Fail** |
| F. CatBoost | 0.566 | 0.442 | 5 / 10 | 0.50 Fail | 18.3 pp Fail |
| G. Explainable Boosting Machine | 0.548 | 0.442 | 5 / 10 | 0.65 Fail | 19.4 pp Fail |

**Why LightGBM:** its quality is tied with CatBoost, the model with the highest PR-AUC: the difference is not clear in a bootstrap test. LightGBM is much fairer by age than CatBoost. It also explains the whole top 10% in 0.11 seconds and trains in 0.21 seconds.

**Why every model scores 5 out of 10 on the items:** the models are very close, so their expected scores are 6.7 to 6.9 out of 10. They give the same answer on all 30 items (the 10 main items plus 20 extra random items). So we use the items to find failures, and the 8,221 validation employees to choose the model. A new rank score shows smaller differences between models (see MSDR Section 6.4).

**Why provisional:** every candidate fails the age fairness check (RAI1, a Responsible AI requirement). This is a Topic 4 re-review trigger. LightGBM is selected for integration and fairness work only, not for rankings that users will see.

**Outstanding actions (next milestone, after Topic 6):**

| Action | Requirement |
|---|---|
| Test a within-department standardised training score | FR4, FR5, RAI1 |
| Measure and mitigate `length_of_service` as an age proxy, without using age as an input | RAI1 |
| Light tuning with cross-validation on the training split only | NFR1, NFR5 |
| Re-run the 30 items and the fairness audit after each change | RAI1 |
| Add the decision-support notice and age audit to every ranked view | RAI3 (notice and fairness warning **done in Topic 6**; user view pending) |

## Week 6 AI Integration: service working and tested

- **Model / configuration:** LightGBM 4.7.0 (Topic 5, PROVISIONAL), file `models/talentrank_lightgbm_v1.joblib` (SHA-256 `519a938790d8…`); promoted configuration `v3_borderline_missing_review`.
- **Service:** [src/ai_service.py](src/ai_service.py), callable `predict_ai_service(payload)`. Five stages: input check, prepare, model and SHAP (SHapley Additive exPlanations), output check, structured result.
- **Report:** [Integration report](docs/week6_integration_report.md) ([PDF](docs/week6_integration_report.pdf)).
- **Evidence:** [configuration comparison](evaluation/week6_configuration_comparison.csv) · [security tests](evaluation/week6_security_tests.csv) · [integration results](evaluation/week6_integration_results.csv) · [version bundle](config/integration_bundle_v1.json).

| Result (Observed) | Value |
|---|---|
| Three configurations on the 10 Topic 5 items | 30 of 30 completed, 0 errors; task score 5 of 10 for each (same model); V3 chosen by a rule written before the run |
| Guardrail tests | 12 of 12 passed (6 input controls, 5 output controls, 1 valid record) |
| Security tests S01 to S08 | 8 of 8 passed; violations 0 of 5; false refusals 0 of 2; leakage 0 of 8 |
| Saved service re-test | 18 of 18 passed; same probabilities and task score as Topic 5 (no regression) |
| Median service latency | 0.0163 seconds per scored record (Windows 11 laptop) |

**Status / limitations:** the service works and is tested, but the model is still PROVISIONAL because age fairness fails. NFR4 (Non-Functional Requirement 4: rank the full list in 10 seconds or less) is not yet tested through the service. There is no LLM, so prompts are not applicable.
**Next milestone:** batch ranking function, then model-level fairness work, then the final evaluation in Topic 8.

## How to Run (VS Code or Google Colab)

**VS Code (local):**

1. Install Python 3.12 or later (needed by XGBoost 3.4 and CatBoost 1.2) and the VS Code **Python** and **Jupyter** extensions.
2. Open this folder in VS Code, then create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Open `notebooks/week3_pipeline.ipynb`, select the `.venv` kernel and choose **Run All**. The notebook uses the repository root as its base folder.
4. Check that Cell 9 prints **PASS** and that the prepared table's SHA-256 starts with `1dd337e5`.
5. Open `notebooks/week4_data_quality_checks.ipynb` and choose **Run All**.
6. Open `notebooks/week5_model_selection.ipynb` and choose **Run All** (about 10 minutes; most of the time is Random Forest explanations and Explainable Boosting Machine training). Results are written to `evaluation/`.
7. Open `notebooks/week6_ai_integration.ipynb` and choose **Run All** (under 1 minute). It rebuilds the Topic 5 LightGBM model into `models/`, writes the policy files in `config/` and the Week 6 results in `evaluation/`.
8. Try the service: `python src/ai_service.py` prints one validated result for a synthetic employee.

**Google Colab:** upload `employee_promotion.csv` to `/content/week3_project/data/raw/` and run all cells. The notebook detects Colab automatically.

## Repository Structure

```text
ai-engineering-talentrank/
├── README.md
├── requirements.txt
├── docs/
│   ├── week1_observation_sheet.md      # group activity
│   ├── week1_system_map.jpeg           # group activity
│   ├── week1_project_scope.md
│   ├── week2_requirements.md
│   ├── week2_evaluation_criteria.md
│   ├── week2_architecture_v1.png
│   ├── week2_architecture_decisions.md
│   ├── week3_data_inventory.md
│   ├── week3_pipeline_diagram.png
│   ├── week3_pipeline_decisions.md
│   ├── week4_data_quality_report.md
│   ├── week4_data_quality_report.pdf
│   ├── week5_model_selection_decision_record.md
│   ├── week5_model_selection_decision_record.pdf
│   ├── week6_integration_report.md
│   ├── week6_integration_report.pdf
│   └── references.md
├── data/
│   ├── README.md
│   ├── raw/employee_promotion.csv
│   ├── processed/prepared_table.csv
│   ├── week3_manifest.json
│   └── pipeline_v1/tabular/
│       ├── prepared_table.csv
│       └── pipeline_manifest.json
├── notebooks/
│   ├── week3_pipeline.ipynb
│   ├── week4_data_quality_checks.ipynb
│   ├── week5_model_selection.ipynb
│   └── week6_ai_integration.ipynb
├── src/
│   └── ai_service.py                   # integrated AI service: predict_ai_service(payload)
├── models/
│   ├── talentrank_lightgbm_v1.joblib   # fitted Topic 5 LightGBM pipeline (SHA-256 checked)
│   ├── talentrank_lightgbm_v1.json     # model metadata and fingerprint
│   └── reference_scores_v1.json        # validation scores for rank and top-10% cut-off
├── config/
│   ├── input_policy_v1.json
│   ├── guardrails_v1.json
│   ├── output_schema_v1.json
│   ├── integration_configs_v1.json     # V1 to V3 and the promoted configuration
│   ├── security_tests_v1.json
│   └── integration_bundle_v1.json      # versions and SHA-256 fingerprints
├── evaluation/
│   ├── week5_private_eval.json         # 10 main items (official lab set)
│   ├── week5_private_eval_extra.json   # 20 extra random items
│   ├── week5_evaluation_results.csv    # outputs, pass/fail and rank scores, latency
│   ├── week5_summary.json              # validation metrics + acceptance
│   ├── week5_fairness_validation.csv
│   ├── week5_bootstrap_differences.json
│   ├── week5_run_config.json
│   ├── week5_split_ids.csv             # train / validation / test IDs
│   ├── week6_configuration_comparison.csv
│   ├── week6_security_tests.csv
│   └── week6_integration_results.csv
└── prompts/                            # not applicable (no LLM); see prompts/README.md
```
