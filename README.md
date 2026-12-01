# Détection de maladies cardiaques : XGBoost (ML) vs LSTM (DL)

Mini-projet de Machine Learning et Deep Learning qui prédit si un patient présente une **maladie cardiaque** (classification binaire : sain / malade) à partir de 13 mesures cliniques, en comparant un modèle de **Machine Learning (XGBoost)** et un modèle de **Deep Learning (LSTM)**.

Méthodologie **CRISP-DM** : Business Understanding → Data Understanding → Data Preparation → Modélisation → Évaluation → Déploiement.

## Jeu de données

[Heart Disease UCI](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data) : **920 patients** issus de 4 centres hospitaliers (Cleveland 304, Hungary 293, VA Long Beach 200, Switzerland 123).

| Variable | Description |
|---|---|
| `age`, `sex` | Âge et sexe |
| `cp` | Type de douleur thoracique |
| `trestbps` | Pression artérielle au repos (mm Hg) |
| `chol` | Cholestérol (mg/dl) |
| `fbs` | Glycémie à jeun > 120 mg/dl |
| `restecg` | ECG au repos |
| `thalch` | Fréquence cardiaque maximale |
| `exang` | Angine induite par l'effort |
| `oldpeak`, `slope` | Dépression et pente du segment ST |
| `ca` | Nombre de vaisseaux colorés (0-3) |
| `thal` | Thalassémie |
| `num` | Cible : 0 = sain, 1 à 4 = malade → binarisée |

Points d'attention : beaucoup de valeurs manquantes (`ca` 66 %, `thal` 53 %, `slope` 34 %) et des valeurs impossibles (172 patients avec `chol = 0`).

## Structure

```
.
├── data/heart_disease_uci.csv
├── notebooks/
│   ├── heart_disease_xgboost_vs_lstm.ipynb   # version finale
│   └── brouillons/version_corrigee_v1.ipynb  # version précédente
├── requirements.txt
└── README.md
```

## Démarche

- **Préparation** : encodage des variables catégorielles (un `LabelEncoder` par colonne), détection des outliers (boxplots, IQR, Z-Score), split stratifié 70 / 15 / 15, valeurs impossibles → NaN, winsorizing, imputation par la médiane, standardisation.
- **Sans fuite de données** : les bornes IQR, les médianes et le scaler sont appris **sur le train uniquement**, puis appliqués à la validation et au test.
- **XGBoost** : réglage par `GridSearchCV` (5 folds, optimisation du F1) et importance des variables.
- **LSTM** : LSTM(64) → Dropout → Dense(32) → BatchNorm → Dropout → sortie sigmoïde, avec EarlyStopping et ReduceLROnPlateau.

## Résultats (jeu de test, 138 patients)

| Métrique | Objectif | XGBoost | LSTM |
|---|---|---|---|
| Accuracy | > 80 % | 77,5 % | 79,7 % |
| Précision | | 0,817 | 0,843 |
| Rappel | | 0,763 | 0,776 |
| F1-Score | > 0,80 | 0,789 | **0,808** |
| AUC-ROC | > 0,85 | **0,894** | 0,880 |

Les deux modèles sont très proches : l'écart n'est pas significatif sur 138 patients. **XGBoost est recommandé** pour un usage clinique grâce à sa meilleure AUC et à son interprétabilité.

> Les résultats du LSTM peuvent légèrement varier d'une exécution à l'autre.

## Exécution

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook heart_disease_xgboost_vs_lstm.ipynb
```

Le notebook sauvegarde les modèles et tout le pipeline de prétraitement dans `models/`.

## Corrections apportées à la version finale

- **Un `LabelEncoder` par colonne** : avant, un seul encodeur était réutilisé, donc seul celui de `thal` était sauvegardé et le modèle ne pouvait pas traiter un nouveau patient.
- **Suppression des fuites de données** : le split est maintenant fait avant le winsorizing et l'imputation, et ces statistiques sont calculées sur le train.
- **Compatibilité** : suppression de `use_label_encoder` (retiré de XGBoost) et sauvegarde Keras au format `.keras` au lieu de `.h5`.
- Pourcentage du Z-Score calculé sur les valeurs non manquantes, chemin du CSV, conclusion mise à jour avec les vrais résultats.
