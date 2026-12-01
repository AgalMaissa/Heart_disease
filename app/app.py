"""Application Flask : prédiction de maladie cardiaque (XGBoost vs LSTM).

Lancement :
    python app.py            puis ouvrir http://127.0.0.1:5000

Si les modèles n'existent pas encore dans app/models/, ils sont entraînés
automatiquement au premier lancement (environ 1 minute).
"""

import json
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import joblib
import numpy as np
import xgboost as xgb
from flask import Flask, jsonify, render_template, request

from pipeline import CHOIX, FEATURES, HeartPreprocessor  # noqa: F401  (pickle)

BASE = Path(__file__).resolve().parent
MODELS = BASE / 'models'
FICHIERS = ['preprocessor.pkl', 'xgboost.pkl', 'lstm.keras', 'resultats.json']

LIBELLES = {
    'age': 'Âge', 'sex': 'Sexe', 'cp': 'Type de douleur thoracique',
    'trestbps': 'Pression artérielle au repos', 'chol': 'Cholestérol',
    'fbs': 'Glycémie à jeun > 120 mg/dl', 'restecg': 'ECG au repos',
    'thalch': 'Fréquence cardiaque max.', 'exang': "Angine à l'effort",
    'oldpeak': 'Dépression ST (oldpeak)', 'slope': 'Pente du segment ST',
    'ca': 'Vaisseaux colorés (ca)', 'thal': 'Thalassémie',
}

app = Flask(__name__)
_modeles = {}


def charger_modeles():
    """Charge (et entraîne si besoin) les modèles une seule fois."""
    if _modeles:
        return _modeles
    if not all((MODELS / f).exists() for f in FICHIERS):
        print('Modèles absents : entraînement en cours (≈ 1 minute)...')
        import train
        train.main()
    from tensorflow.keras.models import load_model
    _modeles['prep'] = joblib.load(MODELS / 'preprocessor.pkl')
    _modeles['xgb'] = joblib.load(MODELS / 'xgboost.pkl')
    _modeles['lstm'] = load_model(MODELS / 'lstm.keras')
    with open(MODELS / 'resultats.json', encoding='utf-8') as f:
        _modeles['resultats'] = json.load(f)
    return _modeles


def valider(donnees: dict):
    """Vérifie les champs du formulaire. Renvoie (patient, erreurs)."""
    patient, erreurs = {}, []
    bornes = {'age': (1, 120), 'trestbps': (0, 300), 'chol': (0, 700),
              'thalch': (40, 250), 'oldpeak': (-5, 10), 'ca': (0, 3)}
    obligatoires = {'age', 'sex', 'cp'}
    for f in FEATURES:
        v = donnees.get(f)
        if isinstance(v, str):
            v = v.strip()
        if v in (None, ''):
            if f in obligatoires:
                erreurs.append(f'« {LIBELLES[f]} » est obligatoire.')
            patient[f] = None
            continue
        if f in bornes:
            try:
                v = float(v)
            except (TypeError, ValueError):
                erreurs.append(f'« {LIBELLES[f]} » doit être un nombre.')
                continue
            bas, haut = bornes[f]
            if not bas <= v <= haut:
                erreurs.append(f'« {LIBELLES[f]} » doit être entre {bas} et {haut}.')
        elif f in CHOIX and v not in CHOIX[f]:
            erreurs.append(f'Valeur inconnue pour « {LIBELLES[f]} ».')
        elif f in ('fbs', 'exang'):
            v = str(v).lower() in ('true', '1', 'oui', 'yes')
        patient[f] = v
    return patient, erreurs


def predire(patient: dict):
    m = charger_modeles()
    x = m['prep'].transform_patient(patient)
    p_xgb = float(m['xgb'].predict_proba(x)[0, 1])
    p_lstm = float(m['lstm'].predict(x.reshape(1, 1, -1), verbose=0)[0, 0])

    # Contribution de chaque variable à la décision XGBoost (valeurs SHAP)
    contribs = m['xgb'].get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0][:-1]
    facteurs = sorted(
        ({'variable': f, 'libelle': LIBELLES[f], 'contribution': round(float(c), 3)}
         for f, c in zip(FEATURES, contribs)),
        key=lambda d: abs(d['contribution']), reverse=True)[:6]

    return {
        'xgboost': round(p_xgb, 4),
        'lstm': round(p_lstm, 4),
        'moyenne': round((p_xgb + p_lstm) / 2, 4),
        'facteurs': facteurs,
        'manquants': [LIBELLES[f] for f in FEATURES if patient.get(f) is None],
    }


@app.route('/')
def accueil():
    return render_template('index.html', r=charger_modeles()['resultats'])


@app.route('/prediction')
def prediction():
    r = charger_modeles()['resultats']
    return render_template('predict.html', choix=CHOIX, libelles=LIBELLES,
                           exemples=r['exemples'])


@app.route('/resultats')
def resultats():
    return render_template('resultats.html', r=charger_modeles()['resultats'],
                           libelles=LIBELLES)


@app.post('/api/predict')
def api_predict():
    donnees = request.get_json(silent=True) or request.form.to_dict()
    patient, erreurs = valider(donnees)
    if erreurs:
        return jsonify({'erreurs': erreurs}), 400
    return jsonify(predire(patient))


@app.get('/api/exemples')
def api_exemples():
    return jsonify(charger_modeles()['resultats']['exemples'])


if __name__ == '__main__':
    charger_modeles()
    app.run(host='127.0.0.1', port=int(os.environ.get('PORT', 5000)), debug=False)
