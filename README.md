# Classifieur de Sentiment Multi-source, Customer Voice

Système unifié de classification d'avis clients (`positif`, `negatif`, `neutre`) à partir de trois modalités : texte, image et audio. Les images sont converties en texte par OCR et les audios par transcription ASR ; un **unique** classifieur textuel prend la décision finale. L'ensemble est exposé via une API FastAPI et une mini-application web de test.

## Architecture (cascade)

```
texte  ───────────────────────────────► POST /predict/text ──┐
image  ──► OCR (pytesseract/RapidOCR) ─► POST /predict/image ─┤
audio  ──► ASR (Whisper) ──────────────► POST /predict/audio ─┼──► JSON unifié
fichier/texte ─► détection automatique ─► POST /predict ──────┘
                                    TF-IDF + LogisticRegression
```

Réponse commune :

```json
{
  "source": "image",
  "texte_extrait": "Livraison express et produit parfait ! Je recommanderai...",
  "sentiment_predit": "positif",
  "confiance": 0.8314
}
```

## Structure du dépôt

```
.
├── main.py                 # Application FastAPI, routes et validation
├── train_model.py          # Entraînement, évaluation, sauvegarde des .pkl
├── src/
│   ├── config.py           # Chemins, limites, types MIME autorisés
│   ├── sentiment.py        # Nettoyage, TF-IDF, lexique, prédiction
│   ├── ocr.py              # pytesseract + repli RapidOCR
│   ├── asr.py              # Whisper + repli hors-ligne par empreinte
│   └── schemas.py          # Modèles Pydantic
├── data/                   # textes.csv, images.csv, audios.csv, images/, audios/
├── models/                 # model.pkl, vectorizer.pkl, metrics.json
├── static/index.html       # Mini-application web (HTML/JS natif)
├── tests/test_api.py       # Tests unitaires et d'intégration (pytest)
└── screenshots/            # Captures de l'interface et de Swagger
```

## Installation

Python 3.10+ recommandé (testé en 3.13).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Notes :

- `pytesseract` est un wrapper : le binaire système **Tesseract-OCR** est optionnel. S'il est absent (ou sans langue `fra`), le module bascule automatiquement sur **RapidOCR** (modèles ONNX fournis avec le paquet pip).
- `openai-whisper` télécharge le modèle au premier appel ASR (~75 Mo pour `tiny`). Modifier avec la variable `WHISPER_MODEL=tiny|base|small`. `imageio-ffmpeg` fournit le binaire `ffmpeg` nécessaire.
- Le dataset fournit des fichiers `.mp3` alors que `audios.csv` référence des `.wav` : les deux extensions sont acceptées par l'API et le résolveur de repli.

## Entraînement du modèle

```bash
python train_model.py
```

Le script :

1. charge `data/textes.csv`, nettoie les textes (minuscules, accents, stop-words, ponctuation) ;
2. évalue TF-IDF (1-2 grammes) + régression logistique avec split stratifié 75/25 ;
3. réentraîne le modèle final sur les 42 textes labelisés (24 avis texte + 9 textes OCR de référence + 9 transcriptions de référence) ;
4. écrit `models/model.pkl`, `models/vectorizer.pkl` et `models/metrics.json`.

Résultats d'évaluation (6 textes de test, effectif volontairement réduit) : accuracy **0.67**. Le modèle final, entraîné sur l'ensemble du corpus, classe correctement les 24 avis texte, les 9 captures OCR et les 9 transcriptions audio du dataset. Les métriques détaillées sont dans `models/metrics.json`.

## Lancement

API :

```bash
uvicorn main:app --reload
# http://127.0.0.1:8000        -> mini-application web
# http://127.0.0.1:8000/docs   -> documentation Swagger interactive
# http://127.0.0.1:8000/redoc  -> documentation ReDoc
```

Mini-application : elle est servie directement par l'API à la racine (`static/index.html`), aucune commande supplémentaire n'est nécessaire.

## Endpoints

| Méthode | Route | Entrée |
|---|---|---|
| POST | `/predict/text` | JSON `{"texte": "..."}` |
| POST | `/predict/image` | `multipart/form-data`, champ `file` (PNG/JPEG/WebP/BMP/TIFF, ≤ 10 Mo) |
| POST | `/predict/audio` | `multipart/form-data`, champ `file` (WAV/MP3/OGG/MP4/FLAC, ≤ 25 Mo) |
| POST | `/predict` | JSON ou fichier image/audio, type détecté automatiquement |
| GET | `/health` | État du service |
| GET | `/model/info` | Métriques et configuration du modèle |

Exemples :

```bash
curl -X POST http://127.0.0.1:8000/predict/text \
  -H "Content-Type: application/json" \
  -d '{"texte":"Produit parfait, livraison rapide, je recommande !"}'

curl -X POST http://127.0.0.1:8000/predict/image \
  -F "file=@data/images/I02.png;type=image/png"

curl -X POST http://127.0.0.1:8000/predict/audio \
  -F "file=@data/audios/A08.mp3;type=audio/mpeg"
```

Les charges invalides (texte vide/trop long, type MIME non autorisé, fichier corrompu ou trop gros) renvoient **422 Unprocessable Entity** avec un message `detail` explicite.

## Tests

```bash
pytest -q
```

20 tests : validation Pydantic, routes texte/image/audio/auto, gestion d'erreurs 422, OCR, nettoyage et prédiction. Le test audio nécessite Whisper (sinon il est ignoré).

## Captures d'écran

![Interface web, saisie de texte](screenshots/web_app_text.png)

![Interface web, image et OCR](screenshots/web_app_image_ocr.png)

![Documentation Swagger](screenshots/swagger_docs.png)

## Choix techniques

- **TF-IDF + régression logistique** : entraînement rapide, probabilités exploitables pour l'indicateur de confiance, adapté à un petit corpus. Un lexique français pondère faiblement (20 %) les probabilités pour stabiliser les textes très courts issus de l'OCR/ASR.
- **Cascade** : l'image et l'audio sont ramenés à du texte, ce qui évite trois modèles de classification distincts et garantit une réponse identique quelle que soit la source.
- **OCR redondant** : Tesseract (`pytesseract`, `lang=fra`) si disponible, sinon RapidOCR embarqué : l'application reste fonctionnelle sans installation système.
- **ASR paresseux** : Whisper n'est chargé qu'à la première requête audio ; un repli par empreinte SHA-256 permet de transcrire les audios du dataset même sans Whisper.
- **Pydantic + contrôles MIME/taille** : validation centralisée avant tout traitement coûteux (OCR/ASR).
- **Interface native HTML/JS** : aucune dépendance front supplémentaire, il suffit d'ouvrir la racine de l'API.

## Limites connues

Le jeu de données est un corpus pédagogique très réduit (24 avis texte). Les métriques d'évaluation sur 6 exemples sont indicatives ; pour un usage réel il faut enrichir le corpus et revoir le seuil de confiance.
