"""
Run the full Titanic pipeline and save model artifacts.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
import xgboost as xgb
import shap
import joblib

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('Set2')

# ============================================================
# 1. LOAD DATA
# ============================================================
df = pd.read_csv('titanic.csv')
print(f'Shape: {df.shape}')
print(df.head())

# Missing values audit
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(1)
print('\nMissing values:')
print(pd.DataFrame({'Missing': missing, 'Pct%': missing_pct}).query('Missing > 0'))

# Target distribution
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
df['Survived'].value_counts().plot(kind='bar', ax=axes[0], color=['#e74c3c', '#2ecc71'])
axes[0].set_title('Survival Distribution')
axes[0].set_xticklabels(['Died', 'Survived'], rotation=0)
sns.histplot(df['Age'].dropna(), bins=30, ax=axes[1], kde=True, color='#3498db')
axes[1].set_title('Age Distribution')
df['Pclass'].value_counts().sort_index().plot(kind='bar', ax=axes[2], color=['#f1c40f', '#e67e22', '#e74c3c'])
axes[2].set_title('Passenger Class Distribution')
axes[2].set_xticklabels(['1st', '2nd', '3rd'], rotation=0)
plt.tight_layout()
plt.savefig('images/eda_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved eda_distributions.png')

# Survival rates
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.barplot(x='Sex', y='Survived', data=df, ax=axes[0])
axes[0].set_title('Survival Rate by Sex (74% female vs 19% male)')
sns.barplot(x='Pclass', y='Survived', data=df, ax=axes[1])
axes[1].set_title('Survival Rate by Class (63% / 47% / 24%)')
sns.barplot(x='Embarked', y='Survived', data=df, ax=axes[2])
axes[2].set_title('Survival Rate by Embarked')
plt.tight_layout()
plt.savefig('images/eda_survival_rates.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved eda_survival_rates.png')

# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================

# 2.1 Extract Title
def extract_title(name):
    title = name.split(',')[1].split('.')[0].strip()
    return title

df['Title'] = df['Name'].apply(extract_title)
print('\nTitle distribution:')
print(df['Title'].value_counts())

df['Title'] = df['Title'].replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})
rare_titles = df['Title'].value_counts()[df['Title'].value_counts() < 10].index.tolist()
print(f'\nRare titles (grouped as "Rare"): {rare_titles}')
df['Title'] = df['Title'].replace(rare_titles, 'Rare')

print('\nConsolidated title distribution:')
print(df['Title'].value_counts())

# Title survival rates — clear signal
print('Survival by Title:')
print(df.groupby('Title')['Survived'].agg(['mean', 'count']).round(3).rename(columns={'mean': 'Survival%', 'count': 'N'}))

# 2.2 Family Size
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

def family_size_cat(size):
    if size == 1:
        return 'Alone'
    elif size <= 4:
        return 'Small'
    else:
        return 'Large'

df['FamilyCategory'] = df['FamilySize'].apply(family_size_cat)
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
print('\nFamily size categories:')
print(df['FamilyCategory'].value_counts())
print('\nSurvival by family category:')
print(df.groupby('FamilyCategory')['Survived'].mean().round(3))

# 2.3 Cabin Presence & Deck
df['HasCabin'] = df['Cabin'].notna().astype(int)
df['Deck'] = df['Cabin'].apply(lambda x: str(x)[0] if pd.notna(x) else 'Unknown')
print('\nHas Cabin distribution:')
print(df['HasCabin'].value_counts())
print('\nSurvival by HasCabin:')
print(df.groupby('HasCabin')['Survived'].mean().round(3))
print('\nDeck distribution:')
print(df['Deck'].value_counts())

# 2.4 Additional Features
df['FarePerPerson'] = df['Fare'] / df['FamilySize']
# AgeClassInteraction will be computed after age imputation
print('Features created so far:', [c for c in df.columns if c not in ['PassengerId','Name','Ticket','Cabin','Survived']])

# ============================================================
# 3. HANDLE MISSING DATA
# ============================================================

# Age: Median imputation by Title and Pclass
age_medians = df.groupby(['Title', 'Pclass'])['Age'].median()
print('\nMedian age by Title & Pclass:')
print(age_medians)

def impute_age(row):
    if pd.isna(row['Age']):
        key = (row['Title'], row['Pclass'])
        if key in age_medians.index and not pd.isna(age_medians[key]):
            return age_medians[key]
        title_median = df.groupby('Title')['Age'].median().get(row['Title'], df['Age'].median())
        return title_median
    return row['Age']

df['Age'] = df.apply(impute_age, axis=1)
print(f'\nMissing Age after imputation: {df["Age"].isnull().sum()}')

# Embarked: Mode imputation
embarked_mode = df['Embarked'].mode()[0]
print(f'Most common Embarked: {embarked_mode}')
df['Embarked'] = df['Embarked'].fillna(embarked_mode)
print(f'Missing Embarked after: {df["Embarked"].isnull().sum()}')

# Fare: Cap outliers at 99th percentile
fare_cap = df['Fare'].quantile(0.99)
df['Fare'] = df['Fare'].clip(upper=fare_cap)
df['FarePerPerson'] = df['Fare'] / df['FamilySize']

# Age*Class interaction
df['AgeClassInteraction'] = df['Age'] * df['Pclass']

print(f'\nFinal missing values:')
remaining = df.isnull().sum()[df.isnull().sum() > 0]
print(remaining if len(remaining) > 0 else 'None — All missing data handled!')

# ============================================================
# 4. ENCODE CATEGORICALS & PREPARE FEATURES
# ============================================================

le_sex = LabelEncoder()
df['Sex_encoded'] = le_sex.fit_transform(df['Sex'])

categorical_cols = ['Embarked', 'Title', 'Deck', 'FamilyCategory']
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin', 'Survived', 'Sex']
feature_cols = [c for c in df.columns if c not in drop_cols]

X = df[feature_cols]
y = df['Survived']

print(f'\nFeature matrix shape: {X.shape}')
print(f'Features ({len(feature_cols)}):')
for i, col in enumerate(feature_cols):
    print(f'  {i+1:2d}. {col}')

# Scale numeric features
numeric_cols = ['Age', 'Fare', 'FarePerPerson', 'FamilySize', 'AgeClassInteraction']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = X_train.copy()
X_test = X_test.copy()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

X_train.head()

# ============================================================
# 5. TRAIN & COMPARE MODELS
# ============================================================

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
    'XGBoost': xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        use_label_encoder=False, eval_metric='logloss', random_state=42
    )
}

cv_results = {}
print('\n=== Cross-Validation Results ===')
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    cv_results[name] = {
        'mean_accuracy': scores.mean(),
        'std_accuracy': scores.std(),
        'scores': scores
    }
    print(f'{name:25s} | CV Accuracy: {scores.mean():.4f} +/- {scores.std():.4f}')

# CV comparison chart
fig, ax = plt.subplots(figsize=(10, 5))
names = list(cv_results.keys())
means = [cv_results[n]['mean_accuracy'] for n in names]
stds = [cv_results[n]['std_accuracy'] for n in names]
bars = ax.barh(names, means, xerr=stds, color=['#3498db', '#2ecc71', '#e74c3c'], edgecolor='black')
ax.set_xlim(0.7, 0.88)
ax.set_xlabel('Cross-Validated Accuracy')
ax.set_title('Model Comparison (5-Fold Stratified CV)')
for bar, mean in zip(bars, means):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2, 
            f'{mean:.4f}', va='center', fontweight='bold')
plt.tight_layout()
plt.savefig('images/model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved model_comparison.png')

# ============================================================
# 6. DETAILED METRICS ON TEST SET
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='mean')  # or 'median', 'most_frequent'

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Train all models on split
final_metrics = {}
fitted_models = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    fitted_models[name] = model
    preds = model.predict(X_test)
    probas = model.predict_proba(X_test)[:, 1]
    final_metrics[name] = {
        'Accuracy': accuracy_score(y_test, preds),
        'Precision': precision_score(y_test, preds),
        'Recall': recall_score(y_test, preds),
        'F1': f1_score(y_test, preds),
        'ROC-AUC': roc_auc_score(y_test, probas)
    }

metrics_df = pd.DataFrame(final_metrics).T
print('\n=== All Models — Test Set Metrics ===')
print(metrics_df.round(4).to_string())

# Best model
best_model = fitted_models['XGBoost']
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]

print('\n=== XGBoost — Detailed Metrics ===')
print(f'Accuracy:  {accuracy_score(y_test, y_pred):.4f}')
print(f'Precision: {precision_score(y_test, y_pred):.4f}')
print(f'Recall:    {recall_score(y_test, y_pred):.4f}')
print(f'F1 Score:  {f1_score(y_test, y_pred):.4f}')
print(f'ROC-AUC:   {roc_auc_score(y_test, y_proba):.4f}')
print('\nClassification Report:')
print(classification_report(y_test, y_pred, target_names=['Died', 'Survived']))

# Confusion matrix & ROC
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Died', 'Survived'], yticklabels=['Died', 'Survived'])
axes[0].set_title('Confusion Matrix (XGBoost)')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[1].plot(fpr, tpr, color='#e74c3c', lw=2, label=f'XGBoost (AUC = {roc_auc_score(y_test, y_proba):.4f})')
axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curve')
axes[1].legend()
plt.tight_layout()
plt.savefig('images/metrics.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved metrics.png')

# ============================================================
# 7. SHAP EXPLAINABILITY
# ============================================================

print('\n=== SHAP Analysis ===')
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)

# Summary plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test, show=False, max_display=15)
plt.title('SHAP Feature Importance (XGBoost)')
plt.tight_layout()
plt.savefig('images/shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved shap_summary.png')

# Bar plot
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, plot_type='bar', show=False, max_display=15)
plt.title('Mean |SHAP| Feature Importance')
plt.tight_layout()
plt.savefig('images/shap_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved shap_bar.png')

# Waterfall for first test passenger
X_train = pd.DataFrame(X_train, columns=feature_cols)
X_test = pd.DataFrame(X_test, columns=feature_cols)
shap_explanation = shap.Explanation(
    values=shap_values[0], 
    base_values=explainer.expected_value,
    data=X_test.iloc[0].values,
    feature_names=X_test.columns.tolist()
)
plt.figure(figsize=(12, 8))
shap.waterfall_plot(shap_explanation, max_display=15, show=False)
plt.title(f'SHAP Waterfall — Passenger #0 (Actual: {y_test.iloc[0]}, Predicted: {y_pred[0]})')
plt.tight_layout()
plt.savefig('images/shap_waterfall.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved shap_waterfall.png')

# Feature importance comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
rf_model = fitted_models['Random Forest']
rf_importance = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=True)
rf_importance.tail(15).plot(kind='barh', ax=axes[0], color='#2ecc71')
axes[0].set_title('Random Forest Feature Importance')

xgb_importance = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=True)
xgb_importance.tail(15).plot(kind='barh', ax=axes[1], color='#e74c3c')
axes[1].set_title('XGBoost Feature Importance')
plt.tight_layout()
plt.savefig('images/feature_importance_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('Saved feature_importance_comparison.png')

# ============================================================
# 8. SAVE MODEL ARTIFACTS
# ============================================================

joblib.dump(best_model, 'model/titanic_xgboost_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(le_sex, 'model/label_encoder_sex.pkl')

inference_config = {
    'feature_cols': feature_cols,
    'numeric_cols': numeric_cols,
    'age_medians': age_medians.to_dict(),
    'embarked_mode': embarked_mode,
    'fare_cap': fare_cap
}
joblib.dump(inference_config, 'model/inference_config.pkl')

print('\nSaved: model/titanic_xgboost_model.pkl, model/scaler.pkl, model/label_encoder_sex.pkl, model/inference_config.pkl')

# ============================================================
# 9. INFERENCE EXAMPLE
# ============================================================

from predict import predict_survival

passenger_1 = {
    'Name': 'Johnson, Mrs. Robert',
    'Sex': 'female',
    'Age': 35,
    'Pclass': 1,
    'SibSp': 1,
    'Parch': 0,
    'Fare': 83.475,
    'Cabin': 'C85',
    'Embarked': 'S'
}

passenger_2 = {
    'Name': 'Smith, Mr. John',
    'Sex': 'male',
    'Age': 22,
    'Pclass': 3,
    'SibSp': 0,
    'Parch': 0,
    'Fare': 7.25,
    'Cabin': None,
    'Embarked': 'S'
}

passenger_3 = {
    'Name': 'Williams, Miss. Emily',
    'Sex': 'female',
    'Age': 8,
    'Pclass': 2,
    'SibSp': 0,
    'Parch': 2,
    'Fare': 26.00,
    'Cabin': None,
    'Embarked': 'S'
}

passengers = [passenger_1, passenger_2, passenger_3]
names = ['Mrs. Johnson (1st class, female, 35, cabin)', 
         'Mr. Smith (3rd class, male, 22, alone)', 
         'Miss Emily (2nd class, female, 8, with parents)']

print('\n' + '=' * 60)
print('   Inference Examples')
print('=' * 60)
for name, passenger in zip(names, passengers):
    result = predict_survival(passenger)
    status = 'SURVIVED' if result['survived'] else 'DIED'
    print(f'\n{name}:')
    print(f'  Prediction:  {status}')
    print(f'  P(Survived): {result["survival_probability"]:.1%}')
    print(f'  P(Died):     {result["death_probability"]:.1%}')

print('\n' + '=' * 60)
print('Pipeline complete!')
