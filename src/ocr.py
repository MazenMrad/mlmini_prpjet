"""Extraction de texte depuis une image (OCR).

Deux moteurs sont supportés :
1. pytesseract (Tesseract-OCR installé localement), chemin principal demandé.
2. RapidOCR (ONNX, embarqué dans le pip package), repli automatique lorsque
   le binaire Tesseract n'est pas présent sur la machine.
"""

from __future__ import annotations

import functools
import io
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


@functools.lru_cache(maxsize=1)
def _rapid_ocr():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


@functools.lru_cache(maxsize=1)
def _tesseract_language() -> str | None:
    if shutil.which("tesseract") is None:
        return None
    try:
        import pytesseract

        languages = set(pytesseract.get_languages(config=""))
    except Exception:
        return None
    if "fra" in languages:
        return "fra"
    if "eng" in languages:
        return "eng"
    return None


def prepare_image(image: Image.Image) -> Image.Image:
    """Mise à l'échelle et contraste pour améliorer l'OCR."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    if max(image.size) < 1200:
        ratio = 1200 / max(image.size)
        image = image.resize(
            (int(image.width * ratio), int(image.height * ratio)), Image.Resampling.LANCZOS
        )
    image = ImageEnhance.Contrast(image).enhance(1.4)
    return image.filter(ImageFilter.SHARPEN)


def _with_tesseract(image: Image.Image, language: str) -> str:
    import pytesseract

    config = "--psm 6"
    return pytesseract.image_to_string(image, lang=language, config=config).strip()


def _with_rapidocr(image: Image.Image) -> str:
    result, _ = _rapid_ocr()(np.array(image))
    if not result:
        return ""
    return " ".join(str(item[1]) for item in result).strip()


def extract_text_from_image(source: bytes | str | Path) -> str:
    """Retourne le texte brut lisible dans une image.

    `source` peut être du bytes, un chemin ou un objet fichier uploadé.
    """
    if hasattr(source, "read"):
        source = source.read()
    if isinstance(source, (bytes, bytearray)):
        image = Image.open(io.BytesIO(source))
    else:
        image = Image.open(source)
    image.load()

    prepared = prepare_image(image)
    language = _tesseract_language()
    if language:
        try:
            text = _with_tesseract(prepared, language)
            if text:
                return text
        except Exception:
            pass
    return _with_rapidocr(prepared)
