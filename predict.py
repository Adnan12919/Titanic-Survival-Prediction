"""
Titanic Survival Prediction — Inference Script
================================================
Loads the trained XGBoost model and preprocessing artifacts to predict
survival for new passengers.

Usage:
    python predict.py

Or import and call:
    from predict import predict_survival
    result = predict_survival({...})
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')


def extract_title(name):
    """Extract title from passenger name (e.g., 'Braund, Mr. Owen Harris' -> 'Mr')"""
    title = name.split(',')[1].split('.')[0].strip()
    return title


def family_size_cat(size):
    if size == 1:
        return 'Alone'
    elif size <= 4:
        return 'Small'
    else:
        return 'Large'


def predict_survival(passenger_dict):
    """
    Predict survival for a new passenger.

    Args:
        passenger_dict: dict with keys:
            Name, Sex, Age, Pclass, SibSp, Parch, Fare, Cabin, Embarked

    Returns:
        dict with 'survived' (0/1), 'survival_probability', 'death_probability'
    """
    # Load artifacts
    model = joblib.load('model/titanic_xgboost_model.pkl')
    scaler = joblib.load('model/scaler.pkl')
    le_sex = joblib.load('model/label_encoder_sex.pkl')
    config = joblib.load('model/inference_config.pkl')

    feature_cols = config['feature_cols']
    numeric_cols = config['numeric_cols']

    # Create DataFrame from input
    p = pd.DataFrame([passenger_dict])

    # === Feature Engineering (same as training) ===

    # Title
    p['Title'] = p['Name'].apply(extract_title)
    rare_titles_list = ['Don', 'Rev', 'Dr', 'Major', 'Lady', 'Sir', 'Col',
                        'Capt', 'Jonkheer', 'Dona', 'Countess']
    p['Title'] = p['Title'].replace(rare_titles_list, 'Rare')
    p['Title'] = p['Title'].replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})

    # Family
    p['FamilySize'] = p['SibSp'] + p['Parch'] + 1
    p['FamilyCategory'] = p['FamilySize'].apply(family_size_cat)
    p['IsAlone'] = (p['FamilySize'] == 1).astype(int)

    # Cabin
    if 'Cabin' in p.columns:
        p['HasCabin'] = p['Cabin'].notna().astype(int)
        p['Deck'] = p['Cabin'].apply(lambda x: str(x)[0] if pd.notna(x) else 'Unknown')
    else:
        p['HasCabin'] = 0
        p['Deck'] = 'Unknown'

    # Additional features
    p['FarePerPerson'] = p['Fare'] / p['FamilySize']
    p['AgeClassInteraction'] = p['Age'] * p['Pclass']

    # === Encoding ===
    p['Sex_encoded'] = le_sex.transform(p['Sex'])

    categorical_cols = ['Embarked', 'Title', 'Deck', 'FamilyCategory']
    p = pd.get_dummies(p, columns=categorical_cols, drop_first=True)

    # Align columns to match training feature set
    for col in feature_cols:
        if col not in p.columns:
            p[col] = 0
    p = p[feature_cols]

    # Scale numeric features
    p[numeric_cols] = scaler.transform(p[numeric_cols])

    # === Predict ===
    pred = model.predict(p)[0]
    prob = model.predict_proba(p)[0]

    return {
        'survived': int(pred),
        'survival_probability': round(float(prob[1]), 4),
        'death_probability': round(float(prob[0]), 4)
    }


if __name__ == '__main__':
    # Example: A first-class woman, age 35, traveling with husband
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

    # Example: A third-class solo male, age 22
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

    # Example: A second-class girl, age 8, with parents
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

    print('=' * 60)
    print('   Titanic Survival Prediction — Inference Examples')
    print('=' * 60)

    for name, passenger in zip(names, passengers):
        result = predict_survival(passenger)
        status = '✓ SURVIVED' if result['survived'] else '✗ DIED'
        print(f'\n{name}:')
        print(f'  Prediction:  {status}')
        print(f'  P(Survived): {result["survival_probability"]:.1%}')
        print(f'  P(Died):     {result["death_probability"]:.1%}')

    print('\n' + '=' * 60)
