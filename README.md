# 🚢 Titanic Survival Prediction

Predict passenger survival on the Titanic using machine learning with **feature engineering**, **missing data strategies**, and **model explainability** (SHAP).

**Dataset**: [Kaggle — Titanic Survival Datasets](https://www.kaggle.com/datasets/bhanupratapbiswas/titanic-survival-datasets)

---

## Project Structure

```
titanic-survival/
├── titanic_survival.ipynb      # Full notebook: EDA → features → models → SHAP
├── predict.py                  # Standalone inference script
├── run_pipeline.py             # Non-interactive pipeline (generates all outputs)
├── titanic_raw.csv             # Source dataset
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── model/
    ├── titanic_xgboost_model.pkl   # Saved XGBoost model
    ├── scaler.pkl                  # StandardScaler for numeric features
    ├── label_encoder_sex.pkl       # LabelEncoder for Sex column
    ├── inference_config.pkl        # Feature columns, medians, thresholds
└── images/                       # Generated visualizations
```

## Feature Engineering

| Feature | Source | Rationale |
|---------|--------|-----------|
| **Title** | `Name` column | Mr/Mrs/Miss/Master encode age+gender+status |
| **FamilySize** | `SibSp + Parch + 1` | Solo vs small vs large family affects survival |
| **FamilyCategory** | FamilySize | Alone / Small(2–4) / Large(5+) |
| **IsAlone** | FamilySize == 1 | Solo travelers had lower survival |
| **HasCabin** | `Cabin` not null | Cabin data present → wealthier passengers |
| **Deck** | `Cabin[0]` | Deck letter (A–G) when available |
| **FarePerPerson** | `Fare / FamilySize` | Economic indicator per individual |
| **AgeClassInteraction** | `Age × Pclass` | Older lower-class passengers fared worst |

## Missing Data Strategy

| Column | Missing | Strategy |
|--------|---------|----------|
| Age | 177 (20%) | **Median by Title & Pclass** — preserves group patterns (e.g., Master→child, 1st-class→older) |
| Cabin | 687 (77%) | **HasCabin flag + Deck** — too sparse to impute; presence is the key signal |
| Embarked | 2 (<1%) | **Mode imputation** (S) |

## Model Results

| Model | CV Accuracy (5-fold) | Test Accuracy | Test F1 | ROC-AUC |
|-------|----------------------|---------------|---------|---------|
| Logistic Regression | 0.831 | 0.832 | 0.776 | 0.864 |
| Random Forest | 0.833 | 0.810 | 0.750 | 0.852 |
| **XGBoost** | **0.832** | **0.793** | **0.713** | **0.841** |

> **Note**: Logistic Regression performs strongly here — the engineered features (Title, HasCabin) create a nearly linearly separable problem. XGBoost excels on CV but generalizes slightly less on this small test split.

## SHAP Explainability — Key Findings

1. **Sex** is the #1 predictor — women survived at ~74% vs ~19% for men
2. **Title** (Mr/Mrs/Miss) encodes gender + social status
3. **Pclass** — 1st class >> 3rd class survival
4. **HasCabin** — proxies wealth (67% survival with cabin vs 30% without)
5. **FamilySize** — small families (2–4) survive best; solo/large families worse
6. **AgeClassInteraction** — older lower-class passengers had worst outcomes

---

## Quick Start

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the notebook
```bash
jupyter notebook titanic_survival.ipynb
```

### Inference Example

```python
from predict import predict_survival

# A first-class woman, age 35, traveling with husband, has cabin
result = predict_survival({
    'Name': 'Johnson, Mrs. Robert',
    'Sex': 'female',
    'Age': 35,
    'Pclass': 1,
    'SibSp': 1,
    'Parch': 0,
    'Fare': 83.475,
    'Cabin': 'C85',
    'Embarked': 'S'
})

print(result)
# {'survived': 1, 'survival_probability': 0.92, 'death_probability': 0.08}
```

Or from the command line:
```bash
python predict.py
```

### Inference Input Fields

| Field | Type | Description |
|-------|------|-------------|
| Name | str | Full name with title (e.g., "Smith, Mr. John") |
| Sex | str | "male" or "female" |
| Age | float | Age in years |
| Pclass | int | 1, 2, or 3 |
| SibSp | int | Number of siblings/spouses aboard |
| Parch | int | Number of parents/children aboard |
| Fare | float | Ticket fare |
| Cabin | str or None | Cabin number (e.g., "C85") or None |
| Embarked | str | "C" (Cherbourg), "Q" (Queenstown), "S" (Southampton) |

---

## Visualizations

All charts are generated automatically:

| File | Content |
|------|---------|
| `eda_distributions.png` | Survival, Age, Class distributions |
| `eda_survival_rates.png` | Survival rates by Sex, Class, Embarked |
| `model_comparison.png` | CV accuracy comparison bar chart |
| `metrics.png` | Confusion matrix + ROC curve |
| `shap_summary.png` | SHAP bee swarm plot |
| `shap_bar.png` | Mean |SHAP| importance |
| `shap_waterfall.png` | Individual prediction explanation |
| `feature_importance_comparison.png` | RF vs XGBoost importance |

## License

MIT — same as the source dataset.
