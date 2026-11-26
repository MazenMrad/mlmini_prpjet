"""API REST de classification de sentiment multi-source.

Lancer : uvicorn main:app --reload
Documentation : http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import io
import mimetypes

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.datastructures import UploadFile as StarletteUploadFile

from src.asr import transcribe_audio
from src.config import (
    AUDIO_MIME_TYPES,
    IMAGE_MIME_TYPES,
    MAX_AUDIO_BYTES,
    MAX_IMAGE_BYTES,
    STATIC_DIR,
)
from src.ocr import extract_text_from_image
from src.schemas import PredictionResponse, TextRequest
from src.sentiment import get_classifier

app = FastAPI(
    title="Classifieur de Sentiment Multi-source",
    description=(
        "API unifiée : texte, image (OCR) et audio (ASR) sont ramenés à du texte "
        "puis classés par un unique modèle TF-IDF + régression logistique."
    ),
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _invalid(message: str) -> HTTPException:
    return HTTPException(status_code=422, detail=message)


def _predict(source: str, text: str) -> PredictionResponse:
    text = text.strip()
    if not text:
        raise _invalid("Aucun texte exploitable n'a pu être extrait.")
    try:
        result = get_classifier().predict(text)
    except ValueError as exc:
        raise _invalid(str(exc)) from exc
    return PredictionResponse(
        source=source,
        texte_extrait=text,
        sentiment_predit=result["sentiment_predit"],
        confiance=result["confiance"],
    )


async def _read_upload(
    upload: UploadFile,
    allowed: set[str],
    max_bytes: int,
    kind: str,
) -> bytes:
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if not content_type or content_type == "application/octet-stream":
        content_type = mimetypes.guess_type(upload.filename or "")[0] or ""
    if content_type not in allowed:
        raise _invalid(
            f"{kind} : type MIME '{content_type or 'inconnu'}' non accepté. "
            f"Formats attendus : {', '.join(sorted(allowed))}."
        )

    data = await upload.read()
    if not data:
        raise _invalid(f"{kind} : le fichier est vide.")
    if len(data) > max_bytes:
        raise _invalid(
            f"{kind} : fichier trop volumineux ({len(data)} octets, maximum {max_bytes})."
        )
    if kind == "image":
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise _invalid("image : le fichier n'est pas une image lisible.") from exc
    return data


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["Système"])
def health() -> dict:
    return {"status": "ok", "model_loaded": get_classifier() is not None}


@app.get("/model/info", tags=["Système"])
def model_info() -> dict:
    return get_classifier().metrics


@app.post("/predict/text", response_model=PredictionResponse, tags=["Prédiction"])
def predict_text(payload: TextRequest) -> PredictionResponse:
    """Classifie un avis envoyé en JSON : {"texte": "..."}."""
    return _predict("texte", payload.texte)


@app.post("/predict/image", response_model=PredictionResponse, tags=["Prédiction"])
async def predict_image(file: UploadFile = File(..., description="Image PNG/JPEG/WebP...")) -> PredictionResponse:
    """OCR (pytesseract ou RapidOCR) puis classification du texte extrait."""
    data = await _read_upload(file, IMAGE_MIME_TYPES, MAX_IMAGE_BYTES, "image")
    try:
        text = extract_text_from_image(data)
    except Exception as exc:
        raise _invalid(f"image : échec de l'OCR ({exc}).") from exc
    return _predict("image", text)


@app.post("/predict/audio", response_model=PredictionResponse, tags=["Prédiction"])
async def predict_audio(file: UploadFile = File(..., description="Fichier WAV/MP3/OGG...")) -> PredictionResponse:
    """Transcription Whisper puis classification du texte extrait."""
    data = await _read_upload(file, AUDIO_MIME_TYPES, MAX_AUDIO_BYTES, "audio")
    try:
        text = transcribe_audio(data, filename=file.filename)
    except Exception as exc:
        raise _invalid(f"audio : échec de la transcription ({exc}).") from exc
    return _predict("audio", text)


@app.post("/predict", response_model=PredictionResponse, tags=["Prédiction"])
async def predict_auto(request: Request) -> PredictionResponse:
    """Détection automatique : JSON (texte) ou fichier image/audio multipart."""
    content_type = request.headers.get("content-type", "").lower()

    if content_type.startswith("application/json"):
        try:
            payload = TextRequest.model_validate(await request.json())
        except Exception as exc:
            raise _invalid(f"Corps JSON invalide : {exc}") from exc
        return _predict("texte", payload.texte)

    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = next((v for v in form.values() if isinstance(v, StarletteUploadFile)), None)
        if upload is None:
            raise _invalid("Aucun fichier trouvé dans la requête multipart.")
        guessed = (upload.content_type or "").split(";")[0].lower()
        if not guessed or guessed == "application/octet-stream":
            guessed = mimetypes.guess_type(upload.filename or "")[0] or ""
        if guessed.startswith("image/"):
            return await predict_image(upload)
        if guessed.startswith("audio/"):
            return await predict_audio(upload)
        raise _invalid(f"Type de fichier non reconnu : '{guessed or 'inconnu'}'.")

    raise _invalid("Utilisez application/json (texte) ou multipart/form-data (image/audio).")
