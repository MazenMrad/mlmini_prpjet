"""Classifieur de sentiment textuel partagé par toutes les sources.

Le coeur du système est un pipeline TF-IDF + régression logistique.
Un petit lexique français vient pondérer les probabilités afin de rendre
le modèle plus robuste sur des textes très courts (captures OCR / ASR).
"""

from __future__ import annotations

import functools
import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np

from .config import LABELS, METRICS_PATH, MODEL_PATH, VECTORIZER_PATH

STOPWORDS = {
    "a", "au", "aux", "ce", "ces", "cette", "dans", "de", "des", "du", "elle",
    "en", "est", "et", "etaient", "etait", "etre", "hors", "il", "ils", "je",
    "la", "le", "les", "leur", "leurs", "lui", "ma", "mais", "me", "mes", "moi",
    "mon", "on", "ou", "par", "pas", "pour", "qu", "que", "qui", "sa", "se",
    "son", "sur", "ta", "te", "tes", "toi", "ton", "tu", "un", "une", "vos",
    "votre", "vous", "y", "d", "l", "m", "n", "s", "t", "c", "j", "qu il",
}

LEXICON = {
    "positif": {
        "excellent", "excellente", "parfait", "parfaite", "magnifique", "superbe",
        "satisfait", "ravie", "ravi", "recommande", "recommanderai", "rapide",
        "rapidite", "qualite", "bravo", "impeccable", "fiable", "exemplaire",
        "appreciee", "bluffe", "intuitif", "fluide", "genial", "formidable",
        "content", "heureux", "etoiles", "attention", "cadeau", "soigne",
        "top", "ideal", "louable", "excellent", "gagnant", "rapidite",
    },
    "negatif": {
        "casse", "decu", "defectueux", "mauvaise", "mauvais", "retard",
        "injoignable", "inadmissible", "arnaque", "fragile", "fissure",
        "impossible", "erreur", "inutilisable", "scandaleux", "mecontent",
        "ecrase", "manquant", "litige", "debite", "fuyez", "complique",
        "defaut", "panne", "rompu", "abime", "cher", "plainte", "reclame",
        "remboursement", "attente", "retour", "decue", "enerve", "fache",
    },
    "neutre": {
        "standard", "notice", "specifications", "dimensions", "statut", "suivi",
        "receptionnee", "reception", "relais", "poids", "dimension", "commande",
        "catalogue", "semaine", "matin", "depose", "terminee", "ordonnee",
        "specifique", "rien", "particulier", "signaler", "prevu", "annonces",
    },
}

NEGATIVE_PATTERNS = (
    r"ne foncti\w* pas",
    r"ne s allume pas",
    r"pas de reponse",
    r"non respect\w*",
    r"aucun remboursement",
    r"toujours en attente",
)

_TOKEN_RE = re.compile(r"(?u)\b\w+\b")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+|\S+@\S+)")


def normalize(text: str) -> str:
    """Minuscules, suppression des accents, URL et ponctuation."""
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def clean_text(text: str) -> str:
    """Normalisation + suppression des stop-words (mots de negation conserves)."""
    tokens = [
        t for t in normalize(text).split()
        if t not in STOPWORDS and (len(t) > 1 or t.isdigit())
    ]
    return " ".join(tokens)


def _softmax(values: np.ndarray) -> np.ndarray:
    exp = np.exp(values - values.max())
    return exp / exp.sum()


def _lexicon_probabilities(raw_text: str) -> np.ndarray | None:
    text = normalize(raw_text)
    tokens = set(text.split())
    scores = {
        label: sum(1 for word in words if word in tokens)
        for label, words in LEXICON.items()
    }
    for pattern in NEGATIVE_PATTERNS:
        if re.search(pattern, text):
            scores["negatif"] += 2
    if sum(scores.values()) == 0:
        return None
    return _softmax(np.array([scores[label] for label in LABELS], dtype=float) * 1.1)


class SentimentClassifier:
    """Charge les artefacts entraînés et fournit `predict`."""

    def __init__(self, model_path: Path = MODEL_PATH, vectorizer_path: Path = VECTORIZER_PATH):
        if not model_path.exists() or not vectorizer_path.exists():
            raise FileNotFoundError(
                "Artefacts introuvables. Lancez d'abord : python train_model.py"
            )
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.labels = list(self.model.classes_)
        self.metrics = self._load_metrics()

    @staticmethod
    def _load_metrics() -> dict:
        if METRICS_PATH.exists():
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return {}

    def predict_proba(self, text: str) -> tuple[str, float, dict[str, float]]:
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Le texte ne contient aucun token exploitable.")
        features = self.vectorizer.transform([cleaned])
        probabilities = self.model.predict_proba(features)[0]

        by_label = {label: float(probabilities[i]) for i, label in enumerate(self.labels)}
        ordered = np.array([by_label.get(label, 0.0) for label in LABELS])

        lexicon = _lexicon_probabilities(text)
        if lexicon is not None:
            ordered = 0.8 * ordered + 0.2 * lexicon

        ordered = ordered / ordered.sum()
        index = int(ordered.argmax())
        return LABELS[index], float(ordered[index]), {
            label: float(value) for label, value in zip(LABELS, ordered)
        }

    def predict(self, text: str) -> dict:
        label, confidence, probabilities = self.predict_proba(text)
        return {
            "sentiment_predit": label,
            "confiance": round(confidence, 4),
            "probabilites": {k: round(v, 4) for k, v in probabilities.items()},
        }


@functools.lru_cache(maxsize=1)
def get_classifier() -> SentimentClassifier:
    """Instance unique (chargement des .pkl une seule fois)."""
    return SentimentClassifier()
