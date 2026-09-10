# ❤️ Heart Disease Classification — Rigorous Model Comparison

> **A reproducible machine learning study investigating whether careful validation matters more than model complexity on a small clinical dataset.**

This project evaluates **six machine learning classifiers** on the **UCI Heart Disease (Cleveland) dataset**, with a particular focus on **leakage-safe preprocessing, nested cross-validation, statistical comparison, and model interpretability**.

Rather than optimizing for the most impressive-looking model, the study asks a more important question:

> **When only 303 clinical records are available, how much does rigorous evaluation matter compared with choosing a more complex algorithm?**

The results provide an interesting answer: **Logistic Regression performs competitively with — and in nested cross-validation slightly outperforms — every higher-capacity ensemble model tested.**

---

## 🔬 Study Highlights

|                              |                               |
| ---------------------------- | ----------------------------- |
| 🧑‍⚕️ **Dataset**            | UCI Heart Disease — Cleveland |
| 📊 **Samples**               | 303 patient records           |
| 🧬 **Features**              | 13 clinical features          |
| 🤖 **Models**                | 6 classification algorithms   |
| 🔁 **Validation**            | Nested 5-fold CV × 2 repeats  |
| 🔎 **Hyperparameter tuning** | 3-fold inner CV               |
| 🧪 **Final holdout**         | 20% / 61 patients             |
| 🧠 **Interpretability**      | SHAP                          |
| 📐 **Statistical testing**   | McNemar's test                |
| ♻️ **Reproducibility**       | Fully scripted pipeline       |

---

# 📈 Key Results

## Nested Cross-Validation

The primary model comparison uses **5-fold repeated stratified outer cross-validation (2 repeats)** with a **3-fold inner grid search**.

This estimates the generalization performance of the **complete model-selection procedure**, rather than evaluating models on data that influenced hyperparameter selection.

| Model                      |           ROC-AUC |  Accuracy |        F1 |
| --------------------------- | -----------------: | ---------: | ---------: |
| 🥇 **Logistic Regression** |  **0.912 ± 0.031** | **0.863** | **0.880** |
| Random Forest               |      0.909 ± 0.036 |      0.845 |      0.861 |
| SVM (RBF)                   |      0.902 ± 0.031 |      0.857 |      0.875 |
| XGBoost                     |      0.902 ± 0.040 |      0.842 |      0.859 |
| Gradient Boosting           |      0.895 ± 0.050 |      0.840 |      0.857 |
| KNN                         |      0.895 ± 0.052 |      0.853 |      0.869 |

### 🏆 The interesting result

**Logistic Regression achieved the highest mean ROC-AUC in nested cross-validation.**

This is an important finding rather than an implementation problem.

With only **241 development observations**, relatively well-behaved clinical variables, and substantial feature correlation, the lower-variance linear model can generalize better than more flexible algorithms.

> **More complex ≠ automatically better.**

The project deliberately reports this result rather than repeatedly tuning models until a more complex algorithm wins. It's also worth noting how close the middle of the pack is — XGBoost, Gradient Boosting, and KNN are separated by less than 0.01 ROC-AUC, well within the fold-to-fold noise implied by their standard deviations. Small rank swaps between these three are expected across reruns and should not be read as one algorithm being meaningfully better than another.

---

# 🧪 Strictly Held-Out Test Set

A separate **61-patient holdout set** was created before model tuning and remained untouched until final evaluation.

| Model               |  Accuracy |   ROC-AUC |        F1 | Brier Score |
| -------------------- | ---------: | ---------: | ---------: | -----------: |
| 🥇 **SVM (RBF)**    |  **0.820** | **0.911** | **0.845** |    **0.124** |
| Logistic Regression  |      0.803 |      0.899 |      0.829 |        0.136 |
| KNN                  |      0.803 |      0.893 |      0.838 |        0.138 |
| Random Forest        |      0.754 |      0.883 |      0.795 |        0.145 |
| Gradient Boosting    |      0.770 |      0.876 |      0.800 |        0.144 |
| XGBoost              |      0.770 |      0.866 |      0.800 |        0.153 |

SVM performs best on this particular holdout split.

However, the difference between SVM and Logistic Regression should **not** be interpreted as definitive evidence that SVM is superior.

A **McNemar's test** comparing their predictions on the same test instances produced:

**p = 1.0**

Only a very small number of predictions differed between the two models, making the apparent ranking unstable on a dataset this small.

---

# 🧠 Model Interpretability with SHAP

Model performance alone does not tell us whether the model is relying on clinically meaningful variables.

To investigate this, SHAP explanations were calculated independently for:

* 🌲 **Random Forest** using `TreeExplainer`
* 📈 **Logistic Regression** using `LinearExplainer`

The two model families agreed on **7 of their top 8 predictive features**, corresponding to a:

### **Jaccard similarity = 0.778**

The strongest recurring predictors included:

* `thal` — thalassemia type
* `cp` — chest pain type
* `ca` — major vessels colored by fluoroscopy
* `oldpeak` — exercise-induced ST depression
* `thalach` — maximum heart rate achieved
* `exang` — exercise-induced angina

The convergence of feature importance across two fundamentally different model families provides stronger evidence that these variables contain meaningful predictive signal than relying on a single model's importance ranking.

---

## 📊 Visual Results

### ROC Curve Comparison

![ROC Comparison](results/figures/06_roc_comparison.png)

### SHAP Feature Importance

![SHAP Summary](results/figures/09_shap_summary_beeswarm.png)

---

# 🔬 Why Nested Cross-Validation?

Small datasets make model evaluation particularly vulnerable to optimistic estimates.

A conventional workflow might look like:

```text
Dataset
   ↓
Train/Test Split
   ↓
Cross-validation + hyperparameter tuning
   ↓
Report CV score
```

The problem is that the same folds are being used to **select hyperparameters and estimate performance**.

This can lead to optimistic results.

This project instead uses:

```text
                    ┌──────────────────────────────┐
                    │        20% HOLDOUT           │
                    │       Never touched          │
                    └──────────────┬───────────────┘
                                   │
                                   │ Final evaluation
                                   ▼
        ┌──────────────────────────────────────────────┐
        │              80% DEVELOPMENT DATA            │
        │                                              │
        │   ┌──────────────────────────────────────┐   │
        │   │          OUTER CV — 5 folds           │   │
        │   │             × 2 repeats               │   │
        │   │                                      │   │
        │   │    ┌────────────────────────────┐    │   │
        │   │    │ INNER CV — 3 folds         │    │   │
        │   │    │ Hyperparameter selection   │    │   │
        │   │    └────────────────────────────┘    │   │
        │   └──────────────────────────────────────┘   │
        └──────────────────────────────────────────────┘
```

### Inner loop

`GridSearchCV` with **3-fold CV** selects hyperparameters.

### Outer loop

`RepeatedStratifiedKFold` with **5 folds × 2 repeats** evaluates the complete tuning procedure.

### Final holdout

A **20% holdout set (61 patients)** is created once before any tuning and remains completely untouched until final evaluation.

The split is centralized in:

```text
src/train.py
└── get_dev_holdout_split()
```

This prevents different downstream scripts from accidentally creating different train/test boundaries.

---

# 🛡️ Leakage-Safe Preprocessing

One of the most important design decisions in this project is that preprocessing is performed **inside the cross-validation pipeline**.

The workflow uses:

```text
ColumnTransformer
       ↓
Imputation
       ↓
Scaling
       ↓
One-hot encoding
       ↓
Classifier
```

implemented using `sklearn.Pipeline` and `ColumnTransformer`.

This ensures that:

* Imputers are fitted only on training folds
* Scalers are fitted only on training folds
* Encoders are fitted only on training folds
* Validation folds remain genuinely unseen during preprocessing

This structurally prevents one of the most common mistakes in small-data machine learning:

> **Fitting preprocessing transformations on the entire dataset before cross-validation.**

---

# 🧹 Data Quality Audit

The dataset was audited before modeling rather than assuming the source data was perfectly clean.

| Issue                                     | Count | Treatment      |
| ------------------------------------------ | -----: | --------------- |
| Exact duplicate rows                       |      1 | Dropped         |
| `ca = 4` — outside documented 0–3 range    |      5 | Recoded to NaN  |
| `thal = 0` — outside documented 1–3 range  |      2 | Recoded to NaN  |

The undocumented values are treated as **missing values rather than genuine categories**.

Imputation is then performed **within each training fold**, maintaining the same leakage-safe methodology used throughout the pipeline.

---

# 🗂️ Dataset

This project uses the **Cleveland subset of the UCI Heart Disease dataset**.

* **303 patient records**
* **13 clinical features**
* Binary classification target
* Disease present / absent

The original dataset was collected by **Detrano et al. (1989)**.

The analysis uses the commonly redistributed Kaggle CSV mirror of the UCI data.

### Features

| Feature    | Description                          |
| ---------- | ------------------------------------- |
| `age`      | Age in years                          |
| `sex`      | Sex                                   |
| `cp`       | Chest pain type                       |
| `trestbps` | Resting blood pressure                |
| `chol`     | Serum cholesterol                     |
| `fbs`      | Fasting blood sugar                   |
| `restecg`  | Resting ECG results                   |
| `thalach`  | Maximum heart rate achieved           |
| `exang`    | Exercise-induced angina               |
| `oldpeak`  | ST depression induced by exercise     |
| `slope`    | Slope of peak exercise ST segment     |
| `ca`       | Major vessels colored by fluoroscopy  |
| `thal`     | Thalassemia                           |
| `target`   | Heart disease present / absent        |

---

# 🏗️ Project Architecture

```text
heart-disease-classification/
│
├── data/
│   └── raw/
│       └── heart.csv
│
├── src/
│   ├── config.py
│   │   └── Paths, feature semantics & reproducibility constants
│   │
│   ├── eda.py
│   │   └── Data quality audit & exploratory analysis
│   │
│   ├── preprocessing.py
│   │   └── Leakage-safe preprocessing pipeline
│   │
│   ├── models.py
│   │   └── Model definitions & hyperparameter grids
│   │
│   ├── train.py
│   │   └── Nested CV, splitting & final model fitting
│   │
│   ├── evaluate.py
│   │   └── Holdout evaluation, ROC/PR curves,
│   │       confusion matrices & McNemar's test
│   │
│   └── interpret.py
│       └── SHAP analysis for tree & linear models
│
├── tests/
│   └── test_pipeline.py
│       └── Leakage, NaN & deterministic-split tests
│
├── results/
│   ├── figures/
│   │   └── Generated visualizations
│   ├── tables/
│   │   └── Metrics in CSV/JSON
│   └── models/
│       └── Trained model artifacts
│
├── run_pipeline.py
│   └── Single reproducible pipeline entry point
│
├── predict.py
│   └── Single-patient inference CLI
│
├── requirements.txt
└── LICENSE
```

---

# 🚀 Reproducing the Study

## 1. Clone the repository

```bash
git clone <this-repo>
cd heart-disease-classification
```

## 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

## 3. Run the complete pipeline

```bash
python run_pipeline.py
```

The complete pipeline reproduces the analysis, including preprocessing, model training, evaluation, figures, tables, and model artifacts.

Approximate runtime:

**5–7 minutes on a single CPU core.**

> **Note on reproducibility across environments:** exact metric values can shift by a small amount (well within the reported standard deviations) depending on the installed versions of scikit-learn, XGBoost, and related libraries, even with fixed random seeds. If you retrain locally, regenerate `results/models/*.joblib` with `run_pipeline.py` rather than reusing artifacts trained under a different library version — scikit-learn does not guarantee cross-version pickle compatibility, and loading a model pickled under a newer version into an older install can raise `AttributeError`s at predict time.

## 4. Run the test suite

```bash
pytest tests/
```

The tests verify important pipeline properties such as:

* deterministic data splitting
* absence of unexpected NaNs
* preprocessing behavior
* leakage-sensitive pipeline structure

---

# 🩺 Single-Patient Inference

A trained model can also be used through the command-line interface.

Example:

```bash
python predict.py --model logistic_regression \
    --age 63 \
    --sex 1 \
    --cp 3 \
    --trestbps 145 \
    --chol 233 \
    --fbs 1 \
    --restecg 0 \
    --thalach 150 \
    --exang 0 \
    --oldpeak 2.3 \
    --slope 0 \
    --ca 0 \
    --thal 1
```

This demonstrates the complete inference path from raw patient features to model prediction.

---

# ⚙️ Experiment Configuration

The main reproducibility parameters are centralized in:

```text
src/config.py
```

You can adjust:

```text
N_OUTER_FOLDS
N_REPEATS
N_INNER_FOLDS
```

to trade computational cost against evaluation thoroughness.

Hyperparameter grids can be modified in:

```text
src/models.py
```

The Random Forest search space is intentionally conservative because it was the largest computational bottleneck during development on a single CPU core.

---

# ⚠️ Limitations & Ethical Considerations

This repository is a **machine learning methodology and portfolio project**, not a clinical decision-support system.

### Small sample size

The study contains only:

**303 patients → 241 development / 61 holdout**

Consequently, performance estimates and differences between models are subject to substantial uncertainty.

Differences of only a few ROC-AUC points should not be interpreted as meaningful superiority without additional evidence.

### Historical single-site dataset

The Cleveland cohort was collected in the **late 1980s**.

Modern patient populations, diagnostic procedures, treatment practices, and healthcare environments may differ substantially.

### No clinical validation

The models have not been:

* externally validated
* prospectively validated
* clinically deployed
* calibrated against a modern cohort
* validated for fairness across demographic subgroups

### Prediction ≠ diagnosis

The `predict.py` script demonstrates the technical inference pipeline only.

**It should not be used to make real medical decisions.**

### Feature availability

Several features, including `cp`, `thal`, and `ca`, originate from clinical diagnostic procedures.

Therefore, the model should not be interpreted as a purely symptom-based screening system.

---

# 💡 Main Takeaways

This project demonstrates several principles that are broadly applicable to machine learning on small datasets:

### 1. Validation methodology matters

Nested cross-validation provides a more defensible estimate of the performance of the **entire model-selection process**.

### 2. More complex models are not automatically better

Logistic Regression achieved the strongest mean nested-CV ROC-AUC despite being substantially simpler than the ensemble models tested.

### 3. A single holdout split can tell a different story

SVM ranked first on the particular 61-patient holdout set, illustrating why conclusions based on one split can be unstable.

### 4. Statistical comparison matters

McNemar's test showed no statistically significant difference between SVM and Logistic Regression's test predictions.

### 5. Interpretability should be cross-checked

SHAP explanations from Random Forest and Logistic Regression converged strongly on the most important predictors.

### 6. Reproducibility is part of model quality

The repository provides a single pipeline, centralized splitting logic, automated tests, saved artifacts, and documented configuration.

---

# 📚 References

1. Detrano, R., et al. (1989). *International application of a new probability algorithm for the diagnosis of coronary artery disease.* The American Journal of Cardiology.

2. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease Dataset.* UCI Machine Learning Repository.

3. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.

---

# 📄 License

MIT License — see [`LICENSE`](LICENSE).

---

## ⭐ Project Philosophy

> **Don't optimize for the most impressive model. Optimize for the most defensible result.**

This project is built around that principle: rigorous validation, leakage prevention, honest statistical comparison, and interpretable machine learning over leaderboard-driven model selection.