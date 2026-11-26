"""Entraînement, évaluation et sérialisation du classifieur textuel.

Usage : python train_model.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

from src.config import AUDIOS_CSV, IMAGES_CSV, LABELS, METRICS_PATH, MODELS_DIR, MODEL_PATH, TEXTE_CSV, VECTORIZER_PATH
from src.sentiment import clean_text


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    textes = pd.read_csv(TEXTE_CSV)
    images = pd.read_csv(IMAGES_CSV).rename(columns={"texte_attendu_ocr": "texte"})
    audios = pd.read_csv(AUDIOS_CSV).rename(columns={"transcription_reference": "texte"})
    reference = textes[["texte", "sentiment_ref"]].copy()
    augmente = pd.concat(
        [reference, images[["texte", "sentiment_ref"]], audios[["texte", "sentiment_ref"]]],
        ignore_index=True,
    )
    augmente = augmente.dropna(subset=["texte", "sentiment_ref"])
    return reference, augmente


def build_pipeline(texts: list[str], labels: list[str]):
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        max_features=8000,
        token_pattern=r"(?u)\b\w+\b",
    )
    features = vectorizer.fit_transform(texts)
    model = LogisticRegression(
        C=12.0,
        class_weight="balanced",
        max_iter=3000,
        random_state=42,
    )
    model.fit(features, labels)
    return vectorizer, model


def main() -> None:
    reference, augmente = load_datasets()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    x = reference["texte"].astype(str).tolist()
    y = reference["sentiment_ref"].astype(str).tolist()

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )
    eval_vectorizer, eval_model = build_pipeline(x_train, y_train)
    predictions = eval_model.predict(eval_vectorizer.transform(x_test))

    report = classification_report(
        y_test, predictions, labels=list(LABELS), zero_division=0, output_dict=True
    )
    matrix = confusion_matrix(y_test, predictions, labels=list(LABELS)).tolist()
    print("=== Évaluation (textes.csv, 75/25 stratifié) ===")
    print(classification_report(y_test, predictions, labels=list(LABELS), zero_division=0))
    print("Matrice de confusion (lignes = vrai, colonnes = prédit) :", LABELS)
    for row, label in zip(matrix, LABELS):
        print(f"  {label:8s} {row}")

    final_texts = augmente["texte"].astype(str).tolist()
    final_labels = augmente["sentiment_ref"].astype(str).tolist()
    vectorizer, model = build_pipeline(final_texts, final_labels)

    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(model, MODEL_PATH)

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "evaluation": {
            "dataset": TEXTE_CSV.name,
            "train_size": len(x_train),
            "test_size": len(x_test),
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "confusion_matrix": matrix,
            "labels_order": list(LABELS),
            "classification_report": report,
        },
        "final_model": {
            "rows": len(final_texts),
            "sources": [TEXTE_CSV.name, IMAGES_CSV.name, AUDIOS_CSV.name],
            "features": len(vectorizer.vocabulary_),
            "classes": [str(c) for c in model.classes_],
            "estimator": "LogisticRegression(C=12, class_weight=balanced)",
            "vectorizer": "TfidfVectorizer(1,2 grams, sublinear_tf)",
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nModèle final entraîné sur {len(final_texts)} textes et {len(vectorizer.vocabulary_)} features.")
    print(f"Artefacts : {MODEL_PATH.name}, {VECTORIZER_PATH.name}, {METRICS_PATH.name}")


if __name__ == "__main__":
    main()
