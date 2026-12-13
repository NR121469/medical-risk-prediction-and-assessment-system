# Medical Risk Prediction and Assessment System

A complete, web-based **Machine Learning** project that assesses the predicted risk of three
medical conditions — **heart disease**, **diabetes** and **breast cancer** — using **real,
publicly available healthcare datasets**.

All models are trained, evaluated, and compared in this repository. Every number
shown in the web application and in this file originates from an actual executed training run
(stored in `trained_models/<module>/metrics.json`) — the values are generated from the training workflow.

---

## 1. Abstract

Medical conditions such as heart disease, diabetes and breast cancer are frequently detected
late, which increases treatment complexity and risk. This project builds a web-based system
that takes clinical measurements entered by a user and produces a machine-learning based risk
indicator for each condition. The system demonstrates the full ML lifecycle — raw data
acquisition, cleaning, exploratory data analysis (EDA), leakage-free preprocessing, stratified
train/test split, training of six classification algorithms, evaluation, model comparison,
best-model selection, explainability, model persistence (joblib) and deployment through a
Flask web application that loads saved models at prediction time.

> **Important:** this system provides **machine-learning-based risk assessment for educational
> and informational purposes. It is not a medical diagnosis and should not replace professional
> medical advice.**

## 2. Problem Statement

Some health applications use fixed rules instead of trained models. This system instead *learns* the relationship between clinical measurements and disease presence from real data, evaluates its performance using established metrics, and documents its limitations. It applies supervised classification to public medical datasets and deploys the selected models through a web interface. The system is an informational tool, not a diagnostic device.

## 3. Objectives

1. Use three real, documented, publicly available medical datasets.
2. Apply documented, domain-justified cleaning rules without modifying raw files.
3. Build a leakage-free preprocessing pipeline (imputation, one-hot encoding, scaling) fitted only on the training split.
4. Train and fairly compare six classification algorithms per module.
5. Select the best model using a **recall-weighted composite score** (recall = 0.4, F1 = 0.3, ROC-AUC = 0.3).
6. Persist models and pipelines with joblib; the web app loads them — it never retrains on requests.
7. Render clear graphs from actual model outputs.
8. Explain predictions using model-native feature importance with careful wording (influence on the model, not medical causation).
9. Keep the code simple, documented, and reproducible.

## 4. Features

- **Three risk-assessment modules**: Heart, Diabetes, Breast Cancer.
- **Real datasets** with documented sources, licenses and limitations.
- **Complete ML pipeline** from raw CSV to deployed prediction.
- **Six classifiers per module**: Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, Gradient Boosting, XGBoost.
- **Full evaluation**: accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, ROC curve.
- **Model comparison** tables and charts driven entirely by `metrics.json`.
- **Prediction explainability**: feature importance with High/Moderate/Low levels.
- **ML Performance dashboard** showing dataset info, selection rationale, tuning results and 10 built-in graphs.
- **Flask web app** (HTML/CSS/JavaScript + Bootstrap 5), responsive and clean.
- **SQLite assessment history** (no personal health data stored).
- **Executed Jupyter notebooks** with real outputs.
- **Automated tests** (pytest) for the ML layer and the backend.

## 5. Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| Data science | pandas, NumPy, scikit-learn, Matplotlib, Seaborn, XGBoost |
| Web backend | Flask |
| Model persistence | joblib |
| Database | SQLite (standard library `sqlite3`) |
| Frontend | HTML5, CSS3, JavaScript, Bootstrap 5 |
| Notebooks | Jupyter (nbconvert-executed) |
| Testing | pytest |

## 6. Dataset Sources

All three datasets are stored unmodified in `data/raw/` and are available from the
University of California, Irvine (UCI) Machine Learning Repository. `scripts/download_datasets.py`
re-downloads all of them from stable public mirror URLs.

| Module | Dataset | Original source | Source URL | Rows (raw) | Features | License |
|---|---|---|---|---|---|---|
| Heart | Heart Disease (Cleveland processed subset) | UCI Heart Disease dataset, Cleveland Clinic Foundation | https://archive.ics.uci.edu/dataset/45/heart+disease | 303 | 13 | UCI academic-use with attribution (copy used is MIT-licensed GitHub mirror `kb22/Heart-Disease-Prediction`) |
| Diabetes | Pima Indians Diabetes Database | UCI / National Institute of Diabetes and Digestive and Kidney Diseases | https://archive.ics.uci.edu/dataset/34/diabetes | 768 | 8 | UCI academic-use with attribution (copy used from GitHub `plotly/datasets`) |
| Breast | Wisconsin Diagnostic Breast Cancer (WDBC) | UCI, Dr. W. H. Wolberg, University of Wisconsin Hospitals | https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic | 569 | 30 | Public UCI repository file with attribution (Wolberg, Street, Mangasarian) |

## 7. Dataset Description

### Heart (UCI Heart Disease / Cleveland subset)
- **Target** `target`: 0 = no heart disease, 1 = heart disease present.
- **Features** (13): age, sex, chest pain type (cp), resting blood pressure (trestbps), serum
  cholesterol (chol), fasting blood sugar >120 mg/dl (fbs), resting ECG (restecg), max heart
  rate achieved (thalach), exercise-induced angina (exang), ST depression (oldpeak), slope of
  peak exercise ST segment (slope), number of major vessels colored by fluoroscopy (ca),
  thalassemia (thal).
- **Class distribution**: 0 → 138, 1 → 165 in the raw file (303 rows); after removing 1 duplicate row, **302** rows are used (0 → 138, 1 → 164).
- **Missing values after cleaning**: `ca` values > 3 and `thal` value 0 (not in the original
  UCI encoding) are treated as missing and median/most-frequent imputed inside the pipeline.
- **Limitations**: small single-centre sample; results are educational, not diagnostic.

### Diabetes (Pima Indians)
- **Target** `Outcome`: 0 = no diabetes, 1 = diabetes present.
- **Features** (8): Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
  DiabetesPedigreeFunction, Age.
- **Class distribution**: 0 → 500, 1 → 268. No duplicates → **768** rows used.
- **Missing values after cleaning**: physiologically impossible zeros in Glucose,
  BloodPressure, SkinThickness, Insulin, BMI are treated as missing and median-imputed.
- **Limitations**: one population (Pima Indian women); limited generalisation.

### Breast cancer (WDBC)
- **Target** `diagnosis`: 0 = benign, 1 = malignant.
- **Features** (30): mean / standard-error / worst values of 10 cell-nucleus measurements
  (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points,
  symmetry, fractal dimension) computed from digitised fine-needle aspirate images.
- **Class distribution**: B → 357, M → 212 (encoded 0/1). No duplicates → **569** rows used.
- **Missing values**: none.
- **Limitations**: single institution + single imaging technique; educational use only.

## 8. System Architecture

```
User browser (HTML/CSS/JS + Bootstrap)
        │  HTTP (GET/POST)
        ▼
  Flask app (app/routes/main.py)
        │  loads saved artefacts (NEVER retrains)
        ▼
  trained_models/<module>/
     model.joblib  +  preprocessor.joblib
        ▲
        │ produced once by
  python -m ml.training.train_all
        ▲
  ml/ (preprocessing, evaluation, visualization, training)
        ▲
  data/raw/*.csv  (real public datasets, unmodified)
        │
        ▼
  database/assessments.db  (SQLite history, no personal data)
```

## 9. ML Workflow

1. **Data acquisition** — raw files downloaded to `data/raw/`, never modified.
2. **Cleaning** — documented rules per dataset (duplicates, invalid codes, impossible zeros).
3. **EDA** — class distribution, histograms, correlation heatmap, box plots (notebooks `01/03/05`).
4. **Preprocessing** — `ColumnTransformer(Pipeline(SimpleImputer, OneHotEncoder/StandardScaler))`,
   **fitted only on the training split** (no data leakage).
5. **Split** — 80% train / 20% test, stratified, random state 42.
6. **Training** — six classifiers per module (notebooks `02/04/06`).
7. **Evaluation** — accuracy, precision, recall, F1, ROC-AUC; confusion matrix + classification report.
8. **Comparison** — table + bar charts from actual test results.
9. **Selection** — composite score = 0.4·recall + 0.3·F1 + 0.3·ROC-AUC.
10. **Tuning (modest)** — `RandomizedSearchCV` (3-fold) on Logistic Regression and Random Forest.
11. **Persistence** — model + preprocessor saved with joblib; `metrics.json` + `feature_importance.json` written.
12. **Deployment** — Flask loads saved artefacts, applies the same pipeline, predicts, stores minimal history.

## 10. Algorithms Used — and why

| Algorithm | Why it is suitable here |
|---|---|
| Logistic Regression | Simple, fast, **interpretable** (coefficients act as per-feature importance); a strong baseline for binary medical classification; well-calibrated `predict_proba`. |
| Decision Tree | Non-parametric, handles non-linear boundaries; its explicit if-then structure is easy to interpret; used with `max_depth=5` to control overfitting. |
| Random Forest | Ensemble of trees: reduces variance vs a single tree, robust to noise, provides model-native feature importance, handles `class_weight="balanced"` for imbalanced classes. |
| K-Nearest Neighbors | Distance-based instance learner; useful as a non-linear non-tree baseline; requires scaling (which our pipeline provides). |
| Gradient Boosting | Sequentially corrects errors of weak learners; usually the strongest classical ensemble on tabular data. |
| XGBoost | Regularised gradient boosting with strong practical performance; used as a regularised boosting model for comparison. |

Models are not added for quantity — each tests a different inductive bias (linear / tree /
distance), which supports a meaningful comparison of different modelling approaches.

## 11. Data Preprocessing

- **Missing values**: `SimpleImputer` — median for numeric, most-frequent for categorical (heart).
- **Categorical variables**: `OneHotEncoder(handle_unknown="ignore")` for the 8 categorical
  heart features.
- **Numerical variables**: `StandardScaler` (z-score) — required by KNN and Logistic Regression.
- **Leakage avoidance**: the `ColumnTransformer` is fitted **only on `X_train`**; `X_test` is
  transformed with those fitted statistics. Imputers and scalers never see test data.
- **Invalid values**: documented per dataset (heart `ca`/`thal` codes; diabetes impossible zeros).
- **Class imbalance**: `class_weight="balanced"` for Logistic Regression, Decision Tree and
  Random Forest; stratified splits preserve class proportions.

## 12. EDA

Per module (see notebooks `01_heart_eda`, `03_diabetes_eda`, `05_breast_eda`):
- class distribution (bar),
- feature distributions (histograms),
- correlation heatmap,
- box plots for outlier inspection,
- descriptive statistics.

Graphs are also stored as PNGs under `app/static/images/<module>_*.png` and shown on the
ML Performance dashboard.

## 13. Model Training

- Split: **80% train / 20% test**, `train_test_split(..., stratify=y, random_state=42)`.
- Each model trains on `X_train_transformed`, predicts on `X_test_transformed`, and,
  where supported, produces `predict_proba` probabilities.
- Training sizes: heart 241/61, diabetes 614/154, breast 455/114.

## 14. Model Evaluation

All reported metrics are computed on the held-out test split by
`ml/evaluation/metrics.py` (accuracy, precision, recall, F1, ROC-AUC, confusion matrix).

**Why accuracy alone is insufficient:** with imbalanced classes a model can be "accurate" by
always predicting the majority class while missing every sick patient. For medical risk
assessment, **recall (sensitivity)** is the priority: a **false negative** (a sick patient
missed) is far more dangerous than a false positive that merely triggers further checks.
F1 balances precision and recall; ROC-AUC summarises ranking quality across all thresholds.

## 15. Model Comparison (actual test-set results)

### Heart — best: **Logistic Regression**
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Composite |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8197 | 0.8235 | 0.8485 | 0.8358 | 0.8961 | **0.8590** |
| Decision Tree | 0.6721 | 0.6667 | 0.7879 | 0.7222 | 0.7143 | 0.7461 |
| Random Forest | 0.7541 | 0.7250 | 0.8788 | 0.7945 | 0.8929 | 0.8577 |
| K-Nearest Neighbors | 0.7705 | 0.7436 | 0.8788 | 0.8056 | 0.8734 | 0.8552 |
| Gradient Boosting | 0.7377 | 0.7429 | 0.7879 | 0.7647 | 0.8485 | 0.7991 |
| XGBoost | 0.7869 | 0.7778 | 0.8485 | 0.8116 | 0.8517 | 0.8384 |

### Diabetes — best: **Random Forest**
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Composite |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7338 | 0.6032 | 0.7037 | 0.6496 | 0.8126 | 0.7201 |
| Decision Tree | 0.7273 | 0.6111 | 0.6111 | 0.6111 | 0.7706 | 0.6589 |
| Random Forest | 0.7273 | 0.5857 | 0.7593 | 0.6613 | 0.8331 | **0.7520** |
| K-Nearest Neighbors | 0.7273 | 0.6250 | 0.5556 | 0.5882 | 0.7900 | 0.6357 |
| Gradient Boosting | 0.7532 | 0.6818 | 0.5556 | 0.6122 | 0.8302 | 0.6550 |
| XGBoost | 0.7597 | 0.6735 | 0.6111 | 0.6408 | 0.8231 | 0.6836 |

### Breast — best: **Logistic Regression**
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Composite |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9737 | 0.9756 | 0.9524 | 0.9639 | 0.9954 | **0.9688** |
| Decision Tree | 0.9298 | 0.9250 | 0.8810 | 0.9024 | 0.8988 | 0.8928 |
| Random Forest | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9980 | 0.9597 |
| K-Nearest Neighbors | 0.9561 | 0.9744 | 0.9048 | 0.9383 | 0.9825 | 0.9382 |
| Gradient Boosting | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9947 | 0.9453 |
| XGBoost | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9944 | 0.9452 |

## 16. Results — best model selection rationale

The final model per module is chosen by **composite score = 0.4·recall + 0.3·F1 + 0.3·ROC-AUC**,
not by accuracy alone:

- **Heart → Logistic Regression** (composite 0.859): highest ROC-AUC (0.896) with strong
  recall (0.849) and the best accuracy (0.820). It is also the most interpretable model —
  ideal for a risk-assessment interface.
- **Diabetes → Random Forest** (composite 0.752): clearly the best recall (0.759) — i.e. it
  misses the fewest diabetic patients — with the highest ROC-AUC (0.833). On noisy Pima data
  the tree ensemble wins.
- **Breast → Logistic Regression** (composite 0.969; accuracy 0.974, AUC 0.995): the WDBC
  features separate classes so cleanly that a regularised linear model is both the best and
  the most interpretable choice.

**Hyperparameter tuning** (`RandomizedSearchCV`, 3-fold, on the two candidate models; exact
parameters and CV/test scores in each `metrics.json`). Example — heart Logistic Regression:
best parameters `{'solver': 'lbfgs', 'C': 0.1}`, CV ROC-AUC 0.9141.

**Confusion matrices (selected model, test set):**
- Heart Logistic Regression: TN=22, FP=6, FN=5, TP=28
- Diabetes Random Forest: TN=71, FP=29, FN=13, TP=41
- Breast Logistic Regression: TN=71, FP=1, FN=2, TP=40

(These are the counts shown on the dashboard; verify against the images — they are read
directly from `metrics.json`.)

## 17. Feature importance / explainability

The project uses **model-native importances** (tree `feature_importances_` or normalised
`|coef_|` for linear models) saved as `feature_importance.json`, displayed as
High/Moderate/Low influence levels. Top features per module:

- **Heart (LR):** cp (chest pain type), ca (vessels), thal — coding-dependent one-hot levels,
  e.g. `cp_0`, `ca_0`, `thal_2`.
- **Diabetes (RF):** Glucose (0.288), BMI (0.171), Age (0.125).
- **Breast (LR):** texture_worst, radius_se, symmetry_worst, …

Wording is deliberately careful: *"this feature had greater influence on the model's
prediction"* — never "this caused your disease". SHAP was considered but intentionally not
added to keep the implementation stable; native importance is sufficient.

## 18. Screenshots

Screenshots cannot be embedded in this README, but the running app (after `python run.py`)
provides: Home page with module cards; three assessment forms; result page with probability
bar, risk category and factor list; ML Performance dashboard with dataset info, comparison
table and 10 real graphs; SQLite-backed history page.

## 19. Installation

Requires Python 3.9+ (tested on 3.12).

```bash
# 1. Clone / unzip the project, then from the project root:
cd Medical-Risk-Prediction-and-Assessment-System

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional but recommended) download / verify datasets
python scripts/download_datasets.py     # skips files already present
python scripts/prepare_processed.py     # writes cleaned copies to data/processed/

# 5. Retrain everything (real run; ~1-2 minutes)
python -m ml.training.train_all

# 6. Run the web app
python run.py
# open http://127.0.0.1:5000
```

The ZIP ships with the datasets already in `data/raw/` and with trained models in
`trained_models/`, so steps 4–5 are optional. A one-shot setup script is provided:
`bash scripts/run_all.sh` (Linux/macOS).

## 20. How to Run / Demo Script

1. `python run.py`, open http://127.0.0.1:5000.
2. Home page → pick **Heart Risk Assessment** → enter the 13 health parameters → **Assess Risk**.
3. Result page shows predicted class, model probability (from `predict_proba`), risk category
   and the influencing factors.
4. Open **ML Model Performance** → switch Heart / Diabetes / Breast tabs → see dataset info,
   model comparison table, confusion matrix, ROC curve, accuracy/PRF comparisons, feature
   importance, class distribution and correlation heatmap.
5. Repeat with **Diabetes** and **Breast** modules.
6. **Assessment History** shows the SQLite log of past predictions.

## 21. Project Structure

```
Medical-Risk-Prediction-and-Assessment-System/
├── app/
│   ├── routes/main.py            # Flask routes
│   ├── services/model_service.py # load saved models + predict
│   ├── services/history_service.py # SQLite history
│   ├── templates/                # base, home, assessment, models, history, about
│   ├── static/css/style.css
│   ├── static/js/main.js
│   └── static/images/            # all graphs (generated, not fabricated)
├── data/
│   ├── raw/     heart.csv | diabetes.csv | wdbc.data   (unmodified)
│   └── processed/ *_clean.csv                          (generated)
├── ml/
│   ├── config.py                 # metadata, sources, licenses, form fields
│   ├── preprocessing/preprocessing.py
│   ├── evaluation/metrics.py
│   ├── visualization/plots.py
│   ├── training/train_all.py     # the real training pipeline
│   └── notebooks/                # 7 executed notebooks
├── scripts/  download_datasets.py | prepare_processed.py | run_all.sh
├── tests/    test_ml.py | test_app.py | conftest.py
├── trained_models/<heart|diabetes|breast>/  model.joblib, preprocessor.joblib,
│                                            metrics.json, feature_importance.json, comparison.csv
├── database/assessments.db                    (created at first run)
├── requirements.txt
├── README.md
└── run.py
```

## 22. Limitations

- Educational tool — **not** a medical device, does **not** diagnose, does **not** recommend treatment.
- Small, single-origin datasets limit generalisation to other populations.
- `predict_proba` outputs are model probabilities, not clinically calibrated risks.
- Risk categories (Lower / Moderate / Higher) are application-level display thresholds, **not**
  clinically validated cut-offs.
- Feature importance describes influence on the model's decision, not biological causation.
- SQLite history is intentionally minimal (no personal health data).

## 23. Future Scope

- Larger multi-centre datasets and external validation.
- Calibrated probabilities (Platt / isotonic) and clinically-validated thresholds.
- SHAP / LIME explainability as a controlled optional feature.
- User accounts and encrypted storage of assessment history.
- More conditions, longitudinal tracking, and health-worker interpretation notes.

## 24. Disclaimer

> This system provides machine-learning-based risk assessment for educational and
> informational purposes. It is not a medical diagnosis and should not replace professional
> medical advice.

## 25. References

1. UCI Heart Disease dataset — https://archive.ics.uci.edu/dataset/45/heart+disease (Cleveland Clinic Foundation).
2. UCI Pima Indians Diabetes — https://archive.ics.uci.edu/dataset/34/diabetes (NIDDK).
3. UCI Breast Cancer Wisconsin (Diagnostic) — https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
   (Wolberg, Street, Mangasarian).
4. Scikit-learn: Pedregosa et al., JMLR 12 (2011) — https://scikit-learn.org.
5. XGBoost: Chen & Guestrin, KDD 2016 — https://xgboost.readthedocs.io.
6. Flask — https://flask.palletsprojects.com.
7. Seaborn & Matplotlib documentation — https://seaborn.pydata.org, https://matplotlib.org.

---

<p align="center"><em>Medical Risk Prediction and Assessment System</em></p>
