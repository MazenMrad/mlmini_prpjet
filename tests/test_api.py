"""Tests unitaires et d'intégration : pytest -q"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from main import app
from src.config import AUDIOS_DIR, IMAGES_DIR
from src.ocr import extract_text_from_image
from src.sentiment import clean_text, get_classifier

client = TestClient(app)
KEYS = {"source", "texte_extrait", "sentiment_predit", "confiance"}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Produit conforme à la description, livraison super rapide, je recommande vivement !", "positif"),
        ("Article reçu cassé et le service client ne répond pas. Très déçu.", "negatif"),
        ("Le colis est arrivé dans les délais annoncés. L'emballage est standard.", "neutre"),
    ],
)
def test_predict_text_ok(text, expected):
    response = client.post("/predict/text", json={"texte": text})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == KEYS
    assert body["source"] == "texte"
    assert body["sentiment_predit"] == expected
    assert 0.0 <= body["confiance"] <= 1.0


@pytest.mark.parametrize(
    "payload",
    [{}, {"texte": ""}, {"texte": "   "}, {"texte": "a" * 5001}, {"texte": 42}],
)
def test_predict_text_bad_payload(payload):
    assert client.post("/predict/text", json=payload).status_code == 422


def test_predict_image_ok():
    data = (IMAGES_DIR / "I01.png").read_bytes()
    response = client.post("/predict/image", files={"file": ("I01.png", data, "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == KEYS
    assert body["source"] == "image"
    assert len(body["texte_extrait"]) > 20
    assert body["sentiment_predit"] == "positif"


def test_predict_image_bad_mime():
    response = client.post(
        "/predict/image", files={"file": ("fake.png", b"bonjour", "text/plain")}
    )
    assert response.status_code == 422


def test_predict_image_not_an_image():
    response = client.post(
        "/predict/image", files={"file": ("fake.png", b"bonjour", "image/png")}
    )
    assert response.status_code == 422


def test_predict_audio_ok():
    if importlib.util.find_spec("whisper") is None:
        pytest.skip("openai-whisper non installé")
    path = AUDIOS_DIR / "A08.mp3"
    if not path.exists():
        path = AUDIOS_DIR / "A08.wav"
    response = client.post(
        "/predict/audio", files={"file": (path.name, path.read_bytes(), "audio/mpeg")}
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == KEYS
    assert body["source"] == "audio"
    assert len(body["texte_extrait"]) > 10
    assert body["sentiment_predit"] == "negatif"


def test_predict_audio_bad_mime():
    response = client.post(
        "/predict/audio", files={"file": ("fake.wav", b"bonjour", "text/plain")}
    )
    assert response.status_code == 422


def test_auto_json():
    response = client.post("/predict", json={"texte": "Excellent produit, très satisfait !"})
    assert response.status_code == 200
    assert response.json()["source"] == "texte"


def test_auto_file_image():
    data = (IMAGES_DIR / "I08.png").read_bytes()
    response = client.post("/predict", files={"file": ("I08.png", data, "image/png")})
    assert response.status_code == 200
    assert response.json()["source"] == "image"
    assert response.json()["sentiment_predit"] == "negatif"


def test_auto_invalid_content_type():
    response = client.post("/predict", content=b"texte", headers={"content-type": "text/plain"})
    assert response.status_code == 422


def test_clean_text_unit():
    assert clean_text("Le PRODUIT est-il Parfait ?!!") == "produit parfait"


def test_ocr_unit():
    text = extract_text_from_image(IMAGES_DIR / "I01.png")
    assert "Livraison" in text and "parfait" in text


def test_classifier_unit():
    result = get_classifier().predict("Livraison super rapide, produit parfait, je recommande !")
    assert result["sentiment_predit"] == "positif"
    assert 0 <= result["confiance"] <= 1
