"""Chemins et constantes partagés par l'ensemble du projet."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
STATIC_DIR = ROOT / "static"
IMAGES_DIR = DATA_DIR / "images"
AUDIOS_DIR = DATA_DIR / "audios"

TEXTE_CSV = DATA_DIR / "textes.csv"
IMAGES_CSV = DATA_DIR / "images.csv"
AUDIOS_CSV = DATA_DIR / "audios.csv"

VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"
MODEL_PATH = MODELS_DIR / "model.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"

LABELS = ("negatif", "neutre", "positif")

MAX_TEXT_LENGTH = 5000
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_AUDIO_BYTES = 25 * 1024 * 1024

IMAGE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/bmp",
    "image/tiff",
}
AUDIO_MIME_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/m4a",
    "audio/ogg",
    "audio/webm",
    "audio/flac",
    "audio/aac",
}
