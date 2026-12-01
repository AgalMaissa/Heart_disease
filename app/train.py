"""Entraîne XGBoost et le LSTM et sauvegarde tout ce dont l'application a besoin.

Usage :
    python train.py

Produit dans app/models/ :
    preprocessor.pkl   pipeline de prétraitement (encodeurs, bornes IQR, médianes, scaler)
    xgboost.pkl        modèle XGBoost
    lstm.keras         modèle LSTM
    resultats.json     métriques, matrices de confusion, courbes ROC, importance
                       des variables, historique du LSTM et patients d'exemple
"""

import json
import os
import time
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, train_test_split
from xgboost import XGBClassifier

from pipeline import FEATURES, HeartPreprocessor

SEED = 42
BASE = Path(__file__).resolve().parent
DATA = BASE.parent / 'data' / 'heart_disease_uci.csv'
MODELS = BASE / 'models'


def metriques(y_vrai, y_pred, y_proba):
    fpr, tpr, _ = roc_curve(y_vrai, y_proba)
    return {
        'accuracy': accuracy_score(y_vrai, y_pred),
        'precision': precision_score(y_vrai, y_pred),
        'recall': recall_score(y_vrai, y_pred),
        'f1': f1_score(y_vrai, y_pred),
        'auc': roc_auc_score(y_vrai, y_proba),
        'confusion': confusion_matrix(y_vrai, y_pred).tolist(),
        'roc': {'fpr': [round(v, 4) for v in fpr], 'tpr': [round(v, 4) for v in tpr]},
    }


def construire_lstm(n_features):
    from tensorflow.keras.layers import (LSTM, BatchNormalization, Dense,
                                         Dropout, Input)
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    modele = Sequential([
        Input(shape=(1, n_features)),
        LSTM(64),
        Dropout(0.3),
        Dense(32, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(1, activation='sigmoid'),
    ])
    modele.compile(optimizer=Adam(learning_rate=0.001),
                   loss='binary_crossentropy', metrics=['accuracy'])
    return modele


def main():
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    MODELS.mkdir(exist_ok=True)

    # ---------- Données ----------
    df = pd.read_csv(DATA)
    y = (df['num'] > 0).astype(int)
    X = df[FEATURES]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)

    # ---------- Prétraitement (appris sur le train uniquement) ----------
    prep = HeartPreprocessor().fit(X_train)
    Xtr, Xva, Xte = prep.transform(X_train), prep.transform(X_val), prep.transform(X_test)

    # ---------- XGBoost ----------
    print('XGBoost : GridSearchCV...')
    grid = GridSearchCV(
        XGBClassifier(eval_metric='logloss', random_state=SEED),
        {'n_estimators': [100, 200], 'max_depth': [3, 5],
         'learning_rate': [0.05, 0.1], 'subsample': [0.8, 1.0]},
        cv=5, scoring='f1', n_jobs=-1)
    grid.fit(Xtr, y_train)
    t0 = time.time()
    xgb = XGBClassifier(**grid.best_params_, eval_metric='logloss', random_state=SEED)
    xgb.fit(Xtr, y_train, eval_set=[(Xva, y_val)], verbose=False)
    t_xgb = time.time() - t0
    proba_xgb = xgb.predict_proba(Xte)[:, 1]
    m_xgb = metriques(y_test, (proba_xgb >= 0.5).astype(int), proba_xgb)
    m_xgb.update(temps=t_xgb, params=grid.best_params_, f1_cv=grid.best_score_)
    print(f"  accuracy={m_xgb['accuracy']:.4f}  f1={m_xgb['f1']:.4f}  auc={m_xgb['auc']:.4f}")

    # ---------- LSTM ----------
    print('LSTM : entraînement...')
    n = Xtr.shape[1]
    lstm = construire_lstm(n)
    t0 = time.time()
    hist = lstm.fit(
        Xtr.reshape(-1, 1, n), y_train,
        validation_data=(Xva.reshape(-1, 1, n), y_val),
        epochs=150, batch_size=32, verbose=0,
        callbacks=[EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
                   ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6)])
    t_lstm = time.time() - t0
    proba_lstm = lstm.predict(Xte.reshape(-1, 1, n), verbose=0).flatten()
    m_lstm = metriques(y_test, (proba_lstm >= 0.5).astype(int), proba_lstm)
    m_lstm.update(temps=t_lstm, epochs=len(hist.history['loss']))
    print(f"  accuracy={m_lstm['accuracy']:.4f}  f1={m_lstm['f1']:.4f}  auc={m_lstm['auc']:.4f}")

    # ---------- Patients d'exemple (jeu de test, jamais vus à l'entraînement) ----------
    test = X_test.copy()
    test['reel'] = y_test.values
    test['p_xgb'] = proba_xgb
    test['p_lstm'] = proba_lstm
    bien_classes = test[((test['p_xgb'] >= 0.5) == (test['reel'] == 1))
                        & ((test['p_lstm'] >= 0.5) == (test['reel'] == 1))]
    exemples = []
    for label, nom, n_ex in [(0, 'Patient sain', 2), (1, 'Patient malade', 2)]:
        lignes = bien_classes[bien_classes['reel'] == label]
        lignes = lignes.reindex((lignes['p_xgb'] - 0.5).abs().sort_values(ascending=False).index)
        for i, (_, r) in enumerate(lignes.head(n_ex).iterrows(), 1):
            patient = {f: (None if pd.isna(r[f]) else (bool(r[f]) if f in ('fbs', 'exang')
                                                       else (r[f].item() if hasattr(r[f], 'item') else r[f])))
                       for f in FEATURES}
            exemples.append({'nom': f'{nom} {i}', 'reel': label, 'patient': patient})
    # Un cas difficile : les deux modèles se trompent ou ne sont pas d'accord
    difficiles = test[((test['p_xgb'] >= 0.5) != (test['reel'] == 1))]
    if len(difficiles):
        r = difficiles.iloc[0]
        patient = {f: (None if pd.isna(r[f]) else (bool(r[f]) if f in ('fbs', 'exang')
                                                   else (r[f].item() if hasattr(r[f], 'item') else r[f])))
                   for f in FEATURES}
        exemples.append({'nom': 'Cas difficile', 'reel': int(r['reel']), 'patient': patient})

    # ---------- Sauvegarde ----------
    joblib.dump(prep, MODELS / 'preprocessor.pkl')
    joblib.dump(xgb, MODELS / 'xgboost.pkl')
    lstm.save(MODELS / 'lstm.keras')

    importance = sorted(zip(FEATURES, xgb.feature_importances_.tolist()),
                        key=lambda t: t[1], reverse=True)
    resultats = {
        'dataset': {
            'patients': len(df), 'malades': int(y.sum()), 'sains': int((y == 0).sum()),
            'centres': df['dataset'].value_counts().to_dict(),
            'manquants': (df[FEATURES].isnull().mean() * 100).round(1).to_dict(),
            'train': len(X_train), 'val': len(X_val), 'test': len(X_test),
        },
        'xgboost': m_xgb,
        'lstm': m_lstm,
        'importance': importance,
        'historique': {k: [round(float(v), 4) for v in vals] for k, vals in hist.history.items()
                       if k in ('loss', 'val_loss', 'accuracy', 'val_accuracy')},
        'exemples': exemples,
    }
    with open(MODELS / 'resultats.json', 'w', encoding='utf-8') as f:
        json.dump(resultats, f, ensure_ascii=False, indent=1, default=float)
    print(f'Modèles et résultats sauvegardés dans {MODELS}')


if __name__ == '__main__':
    main()
