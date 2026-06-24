# 🚢 Titanic Survival Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Best_Model-success)
![SHAP](https://img.shields.io/badge/Explainable_AI-SHAP-purple)
![License](https://img.shields.io/badge/License-MIT-green)

Predict passenger survival on the Titanic using advanced Machine Learning techniques, feature engineering, missing value treatment strategies, and Explainable AI (SHAP). This project demonstrates a complete end-to-end machine learning workflow from exploratory data analysis to deployment-ready inference.

---

# 📌 Project Highlights

✔ Comprehensive Exploratory Data Analysis (EDA)

✔ Advanced Feature Engineering

✔ Intelligent Missing Value Handling

✔ Multiple Machine Learning Models Compared

✔ Explainable AI with SHAP

✔ XGBoost Survival Prediction Model

✔ Deployment-Ready Inference Script

✔ Saved Model Artifacts for Production Use

---

# 📂 Repository Structure

```text
Titanic-Survival-Prediction/
│
├── Titanic_survival.ipynb
├── run_pipeline.py
├── predict.py
├── requirements.txt
├── README.md
├── LICENSE
├── titanic.csv
│
├── model/
│   ├── titanic_xgboost_model.pkl
│   ├── scaler.pkl
│   ├── label_encoder_sex.pkl
│   └── inference_config.pkl
│
└── images/
    ├── eda_distributions.png
    ├── eda_survival_rates.png
    ├── model_comparison.png
    ├── metrics.png
    ├── shap_summary.png
    ├── shap_bar.png
    ├── shap_waterfall.png
    └── feature_importance_comparison.png
```

---

# 📊 Dataset Overview

The Titanic dataset contains passenger demographic, socioeconomic, and travel information from the RMS Titanic disaster.

### Target Variable

| Variable | Description |
|-----------|-------------|
| Survived | 0 = Did Not Survive, 1 = Survived |

### Important Features

- Passenger Class (Pclass)
- Name
- Sex
- Age
- Fare
- Cabin
- Embarked Port
- Family Information

---

# 🧹 Data Cleaning & Missing Value Handling

## Age Imputation

Approximately 20% of Age values were missing.

Instead of using simple mean or median imputation, age values were estimated using:

```python
Median Age by (Title + Passenger Class)
```

This preserves realistic age distributions among different social groups.

Examples:

- Master → Child
- Mr → Adult Male
- Mrs → Adult Female

## Cabin Handling

Over 77% of cabin values were missing.

Instead of imputing cabin numbers:

- Created HasCabin feature
- Extracted Deck information
- Preserved socioeconomic information

## Embarked

Missing embarkation values were replaced with the most frequent embarkation port.

---

# ⚙️ Feature Engineering

| Feature | Purpose |
|----------|----------|
| Title | Extracted from passenger names |
| FamilySize | Family members traveling together |
| FamilyCategory | Alone / Small / Large |
| IsAlone | Solo traveler indicator |
| HasCabin | Cabin availability flag |
| Deck | Extracted deck information |
| FarePerPerson | Fare divided by family size |
| AgeClassInteraction | Age × Passenger Class |

### Why Feature Engineering Matters

These engineered features significantly improved model performance by capturing social status, family structure, and wealth indicators hidden within the original dataset.

---

# 🔍 Exploratory Data Analysis

## Passenger Distribution

![EDA Distribution](images/eda_distributions.png)

### Insights

- Majority of passengers belonged to Third Class.
- Most passengers did not survive.
- Passenger ages were concentrated between 20–40 years.

---

## Survival Rates by Demographics

![Survival Rates](images/eda_survival_rates.png)

### Insights

- Female passengers had dramatically higher survival rates.
- First-class passengers had the highest survival probability.
- Embarkation port showed minor influence on survival.

---

# 🤖 Machine Learning Models

Three classification algorithms were trained and evaluated.

| Model | CV Accuracy | Test Accuracy | ROC-AUC |
|---------|---------:|---------:|---------:|
| Logistic Regression | 0.831 | 0.832 | 0.864 |
| Random Forest | 0.833 | 0.810 | 0.852 |
| XGBoost | 0.832 | 0.793 | 0.841 |

---

# 📈 Model Comparison

![Model Comparison](images/model_comparison.png)

### Observations

- All models performed competitively.
- Logistic Regression generalized exceptionally well.
- XGBoost demonstrated strong cross-validation stability.
- Engineered features reduced the need for highly complex models.

---

# 🎯 Best Model Performance

## XGBoost Classifier

![Metrics](images/metrics.png)

### Evaluation Metrics

| Metric | Score |
|----------|----------|
| Accuracy | 79.3% |
| Precision | Strong |
| Recall | Strong |
| F1 Score | 0.713 |
| ROC-AUC | 0.841 |

### Interpretation

The model provides reliable survival predictions while maintaining strong balance between precision and recall.

---

# 🧠 Explainable AI (SHAP)

One of the most important aspects of this project is model interpretability.

Rather than treating the model as a black box, SHAP explains why predictions are made.

---

## Global Feature Importance

![SHAP Summary](images/shap_summary.png)

### Most Influential Features

1. Sex
2. Passenger Class
3. Title
4. HasCabin
5. Family Size
6. Fare

### Key Insight

Gender was the strongest predictor of survival, followed by social class and wealth indicators.

---

## Mean SHAP Importance

![SHAP Bar](images/shap_bar.png)

The SHAP bar plot confirms which variables consistently contribute the most to prediction outcomes.

---

## Individual Prediction Explanation

![SHAP Waterfall](images/shap_waterfall.png)

This waterfall plot explains exactly why a specific passenger was predicted to survive or not survive.

---

# 📊 Feature Importance Comparison

![Feature Importance](images/feature_importance_comparison.png)

### Comparison

- Random Forest importance rankings
- XGBoost importance rankings
- Agreement between tree-based models

This helps validate the stability of discovered survival factors.

---

# 📌 Key Findings

## Historical Insights

### Gender Effect

Women were significantly more likely to survive than men.

### Passenger Class

First-class passengers had substantially higher survival rates.

### Wealth Indicators

Cabin ownership strongly correlated with survival probability.

### Family Structure

Passengers traveling in small families (2–4 members) achieved the highest survival rates.

### Age & Class Interaction

Older lower-class passengers experienced the poorest outcomes.

---

# 🚀 Quick Start

## Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/Titanic-Survival-Prediction.git

cd Titanic-Survival-Prediction
```

---

## Install Requirements

```bash
pip install -r requirements.txt
```

---

## Run Full Pipeline

```bash
python run_pipeline.py
```

This automatically:

- Performs preprocessing
- Trains models
- Evaluates performance
- Generates visualizations
- Creates SHAP explanations
- Saves model artifacts

---

## Launch Notebook

```bash
jupyter notebook Titanic_survival.ipynb
```

---

# 🔮 Inference Example

```python
from predict import predict_survival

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
```

### Example Output

```python
{
    'survived': 1,
    'survival_probability': 0.92,
    'death_probability': 0.08
}
```

---

# 💾 Saved Model Artifacts

```text
model/
├── titanic_xgboost_model.pkl
├── scaler.pkl
├── label_encoder_sex.pkl
└── inference_config.pkl
```

These files allow deployment without retraining.

---

# 🎯 Project Outcome

This project demonstrates how thoughtful feature engineering, robust preprocessing, explainable AI, and machine learning can transform a classic dataset into a deployment-ready predictive system.

The most important lesson from this project is that meaningful feature engineering and domain knowledge often contribute more to performance improvements than simply increasing model complexity.

---

# 👨‍💻 Author

**Adnan Rahman**

Machine Learning • Data Analytics • Python Development

GitHub: https://github.com/Adnan12919

---

## 📜 License

This project is licensed under the MIT License.
