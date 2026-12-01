"""Prétraitement des données Heart Disease UCI.

Reprend exactement les étapes du notebook (version finale) :
  1. encodage des variables catégorielles (un LabelEncoder par colonne)
  2. valeurs médicalement impossibles (chol = 0, trestbps = 0) -> NaN
  3. winsorizing avec des bornes IQR apprises sur le train
  4. imputation par les médianes du train
  5. standardisation (StandardScaler appris sur le train)

La même classe sert à l'entraînement (fit) et dans l'application Flask
(transform d'un nouveau patient), ce qui garantit que les nouvelles données
sont transformées avec exactement les paramètres de l'entraînement.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalch', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
CAT_COLS = ['sex', 'cp', 'restecg', 'slope', 'thal']
BOOL_COLS = ['fbs', 'exang']
NUM_COLS = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak']
INCONNU = 'inconnu'

# Modalités proposées dans le formulaire (valeur du dataset -> libellé français)
CHOIX = {
    'sex': {'Male': 'Homme', 'Female': 'Femme'},
    'cp': {'typical angina': 'Angine typique',
           'atypical angina': 'Angine atypique',
           'non-anginal': 'Douleur non angineuse',
           'asymptomatic': 'Asymptomatique'},
    'restecg': {'normal': 'Normal',
                'st-t abnormality': 'Anomalie ST-T',
                'lv hypertrophy': 'Hypertrophie ventriculaire gauche'},
    'slope': {'upsloping': 'Ascendante', 'flat': 'Plate',
              'downsloping': 'Descendante'},
    'thal': {'normal': 'Normal', 'fixed defect': 'Défaut fixe',
             'reversable defect': 'Défaut réversible'},
}


def to_bool(value):
    """Convertit True/False/'true'/'1'/… en 1.0, 0.0 ou NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ('true', '1', 'oui', 'yes'):
            return 1.0
        if v in ('false', '0', 'non', 'no'):
            return 0.0
        return np.nan
    return 1.0 if bool(value) else 0.0


class HeartPreprocessor:
    """Pipeline de prétraitement appris sur le jeu d'entraînement."""

    def __init__(self):
        self.encoders = {}
        self.bornes_iqr = {}
        self.medianes = None
        self.scaler = StandardScaler()

    # ---------- étapes sans statistique apprise ----------
    def encode(self, df, fit=False):
        """Encode les colonnes catégorielles et booléennes."""
        df = df.copy()
        for col in CAT_COLS:
            valeurs = df[col].astype(object).where(df[col].notna(), INCONNU).astype(str)
            if fit:
                self.encoders[col] = LabelEncoder().fit(list(valeurs) + [INCONNU])
            enc = self.encoders[col]
            # Modalité jamais vue -> 'inconnu'
            valeurs = valeurs.where(valeurs.isin(enc.classes_), INCONNU)
            df[col] = enc.transform(valeurs)
        for col in BOOL_COLS:
            df[col] = df[col].map(to_bool).astype(float)
        for col in ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        return df[FEATURES]

    @staticmethod
    def valeurs_impossibles(df):
        df = df.copy()
        df.loc[df['chol'] == 0, 'chol'] = np.nan
        df.loc[df['trestbps'] == 0, 'trestbps'] = np.nan
        return df

    # ---------- apprentissage sur le train ----------
    def fit(self, X_train_brut):
        X = self.valeurs_impossibles(self.encode(X_train_brut, fit=True))
        for col in NUM_COLS:
            data = X[col].dropna()
            q1, q3 = data.quantile(0.25), data.quantile(0.75)
            iqr = q3 - q1
            self.bornes_iqr[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
            X[col] = X[col].clip(*self.bornes_iqr[col])
        self.medianes = X.median()
        X = X.fillna(self.medianes)
        self.scaler.fit(X)
        return self

    def transform(self, X_brut):
        X = self.valeurs_impossibles(self.encode(X_brut))
        for col, (bas, haut) in self.bornes_iqr.items():
            X[col] = X[col].clip(bas, haut)
        X = X.fillna(self.medianes)
        return self.scaler.transform(X)

    def transform_patient(self, patient: dict):
        """Transforme un seul patient (dictionnaire) en vecteur standardisé."""
        ligne = {f: patient.get(f, None) for f in FEATURES}
        for f, v in ligne.items():
            if v == '' or v is None:
                ligne[f] = np.nan
        return self.transform(pd.DataFrame([ligne]))
