import io
import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import librosa
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .agent_workflow import build_investigation_report
from demo_config import DEMO_SAMPLES
from panns_assets import PANN_CHECKPOINT_PATH, ensure_panns_assets


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEMO_AUDIO_DIR = PROJECT_DIR / "demo_audio"
DEMO_IMAGE_DIR = PROJECT_DIR / "demo_images"
CLASSIFIER_PATH = PROJECT_DIR / "models" / "panns_esc50_classifier.joblib"
METRICS_PATH = PROJECT_DIR / "panns_results" / "esc50_panns_metrics.json"
SAMPLE_RATE = 32_000
DURATION_SECONDS = 5
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_INVESTIGATION_SECONDS = 30
MAX_INVESTIGATION_FILES = 3
AUDIOSET_SCORE_THRESHOLD = 10.0
MAX_AUDIOSET_CANDIDATES = 5

app = FastAPI(
    title="NeuroSound API",
    description="Environmental sound recognition using PANNs CNN14 and an SVM ensemble.",
    version="1.0.0",
)

allowed_origins = [
    origin.strip()
    for origin in os.environ.get(
        "FRONTEND_ORIGINS", "http://localhost:5173"
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def load_runtime():
    if not CLASSIFIER_PATH.is_file():
        raise RuntimeError(f"PANNs classifier bundle not found: {CLASSIFIER_PATH}")

    ensure_panns_assets()
    from panns_inference import AudioTagging

    classifier_bundle = joblib.load(CLASSIFIER_PATH)
    audio_tagger = AudioTagging(
        checkpoint_path=str(PANN_CHECKPOINT_PATH),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    return classifier_bundle, audio_tagger


def image_url_for(label):
    normalized = label.lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "bark": "dog",
        "dog_barking": "dog",
        "cat_meowing": "cat",
        "meow": "cat",
        "vehicle_horn": "car_horn",
        "horn": "car_horn",
        "rain_on_surface": "rain",
        "thunder": "thunderstorm",
        "baby_cry": "crying_baby",
        "crying": "crying_baby",
        "clock": "clock_alarm",
        "fire": "crackling_fire",
        "footstep": "footsteps",
        "sawing": "hand_saw",
    }
    image_stem = aliases.get(normalized, normalized)
    for extension in (".jpg", ".jpeg", ".png", ".webp"):
        image_path = DEMO_IMAGE_DIR / f"{image_stem}{extension}"
        if image_path.is_file():
            return f"/demo-images/{image_path.name}"
    return None


def audio_set_candidates(scores):
    return [
        {
            **prediction,
            "source": "PANNs AudioSet",
            "image_url": image_url_for(prediction["label"]),
        }
        for prediction in audio_set_top_predictions(scores)
        if prediction["probability"] >= AUDIOSET_SCORE_THRESHOLD
    ]


def audio_set_top_predictions(scores):
    from panns_inference.inference import labels as audioset_labels

    scores = np.asarray(scores).reshape(-1)
    if scores.size != len(audioset_labels):
        raise RuntimeError("PANNs returned an unexpected AudioSet score vector.")

    return [
        {
            "label": audioset_labels[int(index)],
            "probability": float(scores[index]) * 100,
        }
        for index in np.argsort(scores)[::-1][:MAX_AUDIOSET_CANDIDATES]
    ]


def classify_waveform(waveform):
    classifier_bundle, audio_tagger = load_runtime()
    sample_count = SAMPLE_RATE * DURATION_SECONDS
    if waveform.size < sample_count:
        waveform = np.pad(waveform, (0, sample_count - waveform.size))
    else:
        waveform = waveform[:sample_count]

    clipwise_output, embedding = audio_tagger.inference(
        np.expand_dims(waveform.astype(np.float32, copy=False), axis=0)
    )
    classifiers = classifier_bundle["classifiers"]
    class_names = classifier_bundle["class_names"]
    probabilities = np.mean(
        [classifier.predict_proba(embedding)[0] for classifier in classifiers],
        axis=0,
    )
    top_indices = np.argsort(probabilities)[::-1][:5]
    top_predictions = [
        {
            "label": class_names[int(index)],
            "probability": float(probabilities[index]) * 100,
        }
        for index in top_indices
    ]
    predicted_label = top_predictions[0]["label"]
    return {
        "label": predicted_label,
        "confidence": top_predictions[0]["probability"],
        "top_predictions": top_predictions,
        "image_url": image_url_for(predicted_label),
        "sound_candidates": audio_set_candidates(clipwise_output[0]),
        "audioset_predictions": audio_set_top_predictions(clipwise_output[0]),
        "processed_seconds": DURATION_SECONDS,
    }


def analyze_investigation_waveform(waveform):
    sample_count = SAMPLE_RATE * DURATION_SECONDS
    duration_seconds = waveform.size / SAMPLE_RATE
    segment_count = int(np.ceil(waveform.size / sample_count))
    segments = []

    for index in range(segment_count):
        start = index * sample_count
        end = min(start + sample_count, waveform.size)
        prediction = classify_waveform(waveform[start:end])
        segments.append(
            {
                "index": index + 1,
                "start_seconds": round(start / SAMPLE_RATE, 2),
                "end_seconds": round(end / SAMPLE_RATE, 2),
                "label": prediction["label"],
                "confidence": prediction["confidence"],
                "top_predictions": prediction["top_predictions"],
                "audioset_predictions": prediction["audioset_predictions"],
                "image_url": prediction["image_url"],
                "sound_candidates": prediction["sound_candidates"],
            }
        )

    return build_investigation_report(segments, duration_seconds)


async def read_investigation_upload(file):
    if not file.filename or Path(file.filename).suffix.lower() != ".wav":
        await file.close()
        raise HTTPException(
            status_code=415,
            detail=f"{file.filename or 'Each upload'} must be a WAV audio file.",
        )

    audio_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"{file.filename} is empty.",
        )
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{file.filename} exceeds the 25 MB per-file limit.",
        )

    try:
        audio_info = sf.info(io.BytesIO(audio_bytes))
        duration_seconds = (
            audio_info.frames / audio_info.samplerate
            if audio_info.samplerate
            else 0
        )
        if duration_seconds <= 0:
            raise HTTPException(
                status_code=400,
                detail=f"{file.filename} contains no audio.",
            )
        if duration_seconds > MAX_INVESTIGATION_SECONDS:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"{file.filename} is longer than 30 seconds. "
                    "Trim the WAV file and try again."
                ),
            )
        waveform, _ = librosa.load(
            io.BytesIO(audio_bytes), sr=SAMPLE_RATE, mono=True
        )
    except (sf.LibsndfileError, ValueError, RuntimeError, EOFError) as error:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode {file.filename} as a WAV file.",
        ) from error

    if waveform.size == 0:
        raise HTTPException(
            status_code=400,
            detail=f"{file.filename} contains no audio.",
        )
    return file.filename, waveform


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "model": "PANNs CNN14 + five-model SVM ensemble",
        "model_bundle_available": CLASSIFIER_PATH.is_file(),
    }


@app.get("/api/metrics")
def metrics():
    if not METRICS_PATH.is_file():
        raise HTTPException(status_code=503, detail="Evaluation metrics are unavailable.")
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        evaluation = json.load(file)
    return {
        "mean_accuracy": evaluation["mean_accuracy"] * 100,
        "mean_f1_macro": evaluation["mean_f1_macro"] * 100,
        "unique_test_samples": evaluation["unique_test_samples"],
        "test_samples_appear_once": evaluation["test_samples_appear_once"],
        "evaluation_protocol": evaluation["evaluation_protocol"],
        "fold_results": [
            {
                "fold": fold["fold"],
                "accuracy": fold["accuracy"] * 100,
                "f1_macro": fold["f1_macro"] * 100,
            }
            for fold in evaluation["fold_results"]
        ],
    }


@app.get("/api/demos")
def demos():
    samples = []
    for sample in DEMO_SAMPLES:
        if not (DEMO_AUDIO_DIR / sample["filename"]).is_file():
            continue
        samples.append(
            {
                **sample,
                "audio_url": f"/demo-audio/{sample['filename']}",
                "image_url": image_url_for(sample["category"]),
            }
        )
    return samples


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename or Path(file.filename).suffix.lower() != ".wav":
        raise HTTPException(status_code=415, detail="Please upload a WAV audio file.")

    audio_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="The uploaded WAV file is empty.")
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The WAV file must be 25 MB or smaller.")

    try:
        waveform, _ = librosa.load(
            io.BytesIO(audio_bytes), sr=SAMPLE_RATE, mono=True
        )
    except (sf.LibsndfileError, ValueError, RuntimeError, EOFError) as error:
        raise HTTPException(
            status_code=400, detail="Could not decode this WAV file."
        ) from error

    if waveform.size == 0:
        raise HTTPException(status_code=400, detail="The WAV file contains no audio.")
    return await run_in_threadpool(classify_waveform, waveform)


@app.post("/api/agent/analyze")
async def investigate(file: UploadFile = File(...)):
    _, waveform = await read_investigation_upload(file)
    return await run_in_threadpool(analyze_investigation_waveform, waveform)


@app.post("/api/agent/analyze-batch")
async def investigate_batch(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Choose at least one WAV file.")
    if len(files) > MAX_INVESTIGATION_FILES:
        for file in files:
            await file.close()
        raise HTTPException(
            status_code=413,
            detail="Choose no more than three WAV files per investigation.",
        )

    recordings = []
    for file in files:
        filename, waveform = await read_investigation_upload(file)
        recordings.append((filename, waveform))

    reports = []
    for filename, waveform in recordings:
        report = await run_in_threadpool(analyze_investigation_waveform, waveform)
        reports.append({"filename": filename, "report": report})

    return {
        "file_count": len(reports),
        "files": reports,
        "disclaimer": (
            "Model-predicted sound candidates are not guaranteed source separation "
            "or verified events."
        ),
    }


app.mount(
    "/demo-audio",
    StaticFiles(directory=str(DEMO_AUDIO_DIR)),
    name="demo-audio",
)
app.mount(
    "/demo-images",
    StaticFiles(directory=str(DEMO_IMAGE_DIR)),
    name="demo-images",
)
