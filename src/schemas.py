"""Schémas Pydantic de validation et de réponse."""

from pydantic import BaseModel, ConfigDict, Field

from src.config import MAX_TEXT_LENGTH


class TextRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    texte: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH, description="Avis client à classifier")


class PredictionResponse(BaseModel):
    source: str
    texte_extrait: str
    sentiment_predit: str
    confiance: float
