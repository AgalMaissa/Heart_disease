"""Tests de l'application Flask : python -m pytest tests/"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

import pytest  # noqa: E402

from app import app as flask_app  # noqa: E402

PATIENT_A_RISQUE = {
    'age': 63, 'sex': 'Male', 'cp': 'asymptomatic', 'trestbps': 145, 'chol': 233,
    'fbs': 'true', 'restecg': 'lv hypertrophy', 'thalch': 110, 'exang': 'true',
    'oldpeak': 2.3, 'slope': 'flat', 'ca': '2', 'thal': 'reversable defect',
}


@pytest.fixture()
def client():
    flask_app.config['TESTING'] = True
    return flask_app.test_client()


@pytest.mark.parametrize('url', ['/', '/prediction', '/resultats', '/api/exemples'])
def test_pages(client, url):
    assert client.get(url).status_code == 200


def test_prediction_patient_a_risque(client):
    r = client.post('/api/predict', json=PATIENT_A_RISQUE).get_json()
    assert 0 <= r['xgboost'] <= 1 and 0 <= r['lstm'] <= 1
    assert r['xgboost'] > 0.5 and r['lstm'] > 0.5
    assert len(r['facteurs']) == 6


def test_champs_facultatifs_vides(client):
    r = client.post('/api/predict', json={'age': 40, 'sex': 'Female', 'cp': 'non-anginal'})
    assert r.status_code == 200
    assert len(r.get_json()['manquants']) == 10


def test_validation(client):
    r = client.post('/api/predict', json={'age': 'abc', 'sex': 'X'})
    assert r.status_code == 400
    assert len(r.get_json()['erreurs']) == 3


def test_exemples_bien_classes(client):
    """Les patients d'exemple sains/malades sont correctement classés par les deux modèles."""
    for e in client.get('/api/exemples').get_json():
        if e['nom'] == 'Cas difficile':
            continue
        p = {k: ('' if v is None else v) for k, v in e['patient'].items()}
        r = client.post('/api/predict', json=p).get_json()
        assert (r['xgboost'] >= 0.5) == bool(e['reel'])
        assert (r['lstm'] >= 0.5) == bool(e['reel'])
