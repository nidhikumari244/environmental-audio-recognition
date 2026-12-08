import json
import os
from pathlib import Path

import gradio as gr
import joblib
import librosa
import numpy as np
import soundfile as sf
import spaces
import torch
from panns_inference import AudioTagging, inference as panns_inference

from agent_workflow import build_investigation_report
from panns_assets import PANN_CHECKPOINT_PATH, ensure_panns_assets


ROOT = Path(__file__).resolve().parent
CLASSIFIER_PATH = ROOT / "models" / "panns_esc50_classifier.joblib"
METRICS_PATH = ROOT / "panns_results" / "esc50_panns_metrics.json"
SAMPLE_RATE = 32_000
WINDOW_SECONDS = 5
MAX_DURATION_SECONDS = 30
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_INVESTIGATION_FILES = 3
AUDIOSET_SCORE_THRESHOLD = 10.0
MAX_AUDIOSET_CANDIDATES = 5
AVAILABLE_IMAGE_STEMS = {
    "car_horn",
    "cat",
    "church_bells",
    "clock_alarm",
    "crackling_fire",
    "crying_baby",
    "dog",
    "footsteps",
    "glass_breaking",
    "hand_saw",
    "helicopter",
    "rain",
    "siren",
    "train",
    "thunderstorm",
    "wind",
}

if not CLASSIFIER_PATH.is_file():
    raise FileNotFoundError(
        f"Classifier bundle is missing from this Space: {CLASSIFIER_PATH}"
    )

ensure_panns_assets()
CLASSIFIER_BUNDLE = joblib.load(CLASSIFIER_PATH)
AUDIO_TAGGER = AudioTagging(
    checkpoint_path=str(PANN_CHECKPOINT_PATH),
    device="cuda",
)


def load_wav(path, max_duration_seconds):
    if not path:
        raise ValueError("Choose a WAV recording first.")
    if Path(path).suffix.lower() != ".wav":
        raise ValueError("Only WAV recordings are supported.")
    if os.path.getsize(path) > MAX_UPLOAD_BYTES:
        raise ValueError("The WAV file must be 25 MB or smaller.")

    try:
        audio_info = sf.info(path)
        duration_seconds = (
            audio_info.frames / audio_info.samplerate
            if audio_info.samplerate
            else 0
        )
        if duration_seconds <= 0:
            raise ValueError("The WAV file contains no audio.")
        if duration_seconds > max_duration_seconds:
            raise ValueError(
                f"Recordings must be {max_duration_seconds} seconds or shorter."
            )
        waveform, _ = librosa.load(
            path,
            sr=SAMPLE_RATE,
            mono=True,
            duration=max_duration_seconds,
        )
    except (sf.LibsndfileError, RuntimeError, EOFError) as error:
        raise ValueError("Could not decode this WAV file.") from error

    if waveform.size == 0:
        raise ValueError("The WAV file contains no audio.")
    return waveform.astype(np.float32, copy=False), duration_seconds


def classify_waveform(waveform):
    sample_count = SAMPLE_RATE * WINDOW_SECONDS
    if waveform.size < sample_count:
        waveform = np.pad(waveform, (0, sample_count - waveform.size))
    else:
        waveform = waveform[:sample_count]

    clipwise_output, embedding = AUDIO_TAGGER.inference(
        np.expand_dims(waveform.astype(np.float32, copy=False), axis=0)
    )
    classifiers = CLASSIFIER_BUNDLE["classifiers"]
    class_names = CLASSIFIER_BUNDLE["class_names"]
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
    return {
        "label": top_predictions[0]["label"],
        "confidence": top_predictions[0]["probability"],
        "top_predictions": top_predictions,
        "sound_candidates": audio_set_candidates(clipwise_output[0]),
        "audioset_predictions": audio_set_top_predictions(clipwise_output[0]),
        "processed_seconds": WINDOW_SECONDS,
    }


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
    if image_stem in AVAILABLE_IMAGE_STEMS:
        return f"/demo-images/{image_stem}.jpg"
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
    scores = np.asarray(scores).reshape(-1)
    if scores.size != len(panns_inference.labels):
        raise RuntimeError("PANNs returned an unexpected AudioSet score vector.")

    return [
        {
            "label": panns_inference.labels[int(index)],
            "probability": float(scores[index]) * 100,
        }
        for index in np.argsort(scores)[::-1][:MAX_AUDIOSET_CANDIDATES]
    ]


@spaces.GPU(duration=60)
def classify_file(path):
    waveform, duration_seconds = load_wav(path, WINDOW_SECONDS)
    prediction = classify_waveform(waveform)
    return {
        **prediction,
        "image_url": None,
        "recording_seconds": round(duration_seconds, 2),
        "model": "PANNs CNN14 + five-model ESC-50 SVM ensemble",
    }


def analyze_investigation_waveform(waveform, duration_seconds):
    sample_count = SAMPLE_RATE * WINDOW_SECONDS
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
                "sound_candidates": prediction["sound_candidates"],
            }
        )

    return build_investigation_report(segments, duration_seconds)


@spaces.GPU(duration=120)
def investigate_file(path):
    waveform, duration_seconds = load_wav(path, MAX_DURATION_SECONDS)
    return analyze_investigation_waveform(waveform, duration_seconds)


@spaces.GPU(duration=120)
def investigate_files(paths):
    if not paths:
        raise ValueError("Choose at least one WAV recording.")
    if len(paths) > MAX_INVESTIGATION_FILES:
        raise ValueError("Choose no more than three WAV recordings per investigation.")

    reports = []
    for path in paths:
        waveform, duration_seconds = load_wav(path, MAX_DURATION_SECONDS)
        reports.append(
            {
                "filename": Path(path).name,
                "report": analyze_investigation_waveform(
                    waveform, duration_seconds
                ),
            }
        )
    return {
        "file_count": len(reports),
        "files": reports,
        "disclaimer": (
            "Model-predicted sound candidates are not guaranteed source separation "
            "or verified events."
        ),
    }


def timeline_rows(report):
    return [
        [
            f"{segment['start_seconds']:.1f}–{segment['end_seconds']:.1f}s",
            segment["label"].replace("_", " "),
            f"{segment['confidence']:.1f}%",
            "Review suggested" if segment["review_required"] else "No review flag",
        ]
        for segment in report["segments"]
    ]


def investigation_summary(batch):
    lines = ["### Investigation summary"]
    for item in batch["files"]:
        report = item["report"]
        event_lines = [
            f"- **{event['label'].replace('_', ' ')}** ({event['source']}): "
            f"{event['count']} window(s), "
            f"{event['average_confidence']:.1f}% average score"
            for event in report["event_counts"]
        ]
        lines.extend(
            [
                f"#### {item['filename']}",
                report["summary"],
                "**Sound candidates**",
                *(event_lines or ["- No sound candidates were returned."]),
                "**Suggested next steps**",
                *(f"- {recommendation}" for recommendation in report["recommendations"]),
            ]
        )
    lines.extend(["", f"> {batch['disclaimer']}"])
    return "\n\n".join(lines)


def load_metrics_markdown():
    if not METRICS_PATH.is_file():
        return "Evaluation metrics are unavailable."
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        metrics = json.load(file)
    return (
        "### ESC-50 held-out fold evaluation\n"
        f"- Mean accuracy: **{metrics['mean_accuracy'] * 100:.2f}%**\n"
        f"- Mean macro F1: **{metrics['mean_f1_macro'] * 100:.2f}%**\n"
        f"- Test clips: **{metrics['unique_test_samples']:,}**\n\n"
        "These are the mean scores of the individual fold classifiers on their "
        "respective held-out folds. They are not a separate evaluation of the "
        "live probability-averaged ensemble."
    )


def predict_for_ui(path):
    try:
        result = classify_file(path)
        return (
            result,
            {item["label"].replace("_", " "): item["probability"]
             for item in result["top_predictions"]},
        )
    except (ValueError, OSError) as error:
        raise gr.Error(str(error)) from error


def investigate_for_ui(paths):
    try:
        batch = investigate_files(paths)
        rows = []
        traces = []
        for item in batch["files"]:
            report = item["report"]
            rows.extend(
                [
                    [
                        item["filename"],
                        f"{segment['start_seconds']:.1f}–{segment['end_seconds']:.1f}s",
                        segment["label"].replace("_", " "),
                        ", ".join(
                            f"{candidate['label']} ({candidate['probability']:.1f}%)"
                            for candidate in segment["sound_candidates"]
                        ),
                        f"{segment['confidence']:.1f}%",
                        "Review suggested"
                        if segment["review_required"]
                        else "No review flag",
                    ]
                    for segment in report["segments"]
                ]
            )
            traces.append({"filename": item["filename"], "steps": report["agent_trace"]})
        return (
            batch,
            investigation_summary(batch),
            rows,
            traces,
        )
    except (ValueError, OSError) as error:
        raise gr.Error(str(error)) from error


with gr.Blocks(title="NeuroSound Acoustic Investigation") as demo:
    gr.Markdown(
        "# NeuroSound\n"
        "### Deep Learning-Driven Acoustic Monitoring & Surveillance System\n"
        "PANNs CNN14 embeddings · ESC-50 SVM ensemble · privacy-conscious audio analysis"
    )

    with gr.Tab("Quick classification"):
        quick_audio = gr.File(
            label="WAV clip (up to 5 seconds, 25 MB)",
            file_types=[".wav"],
            type="filepath",
        )
        classify_button = gr.Button("Classify with PANNs", variant="primary")
        quick_json = gr.JSON(label="Prediction details")
        quick_label = gr.Label(label="Top model scores", num_top_classes=5)
        classify_button.click(
            predict_for_ui,
            inputs=quick_audio,
            outputs=[quick_json, quick_label],
            api_name="classify",
        )

    with gr.Tab("Agent investigation"):
        investigation_audio = gr.File(
            label="Up to three WAV recordings (each up to 30 seconds, 25 MB)",
            file_types=[".wav"],
            file_count="multiple",
            type="filepath",
        )
        investigate_button = gr.Button(
            "Run acoustic investigation",
            variant="primary",
        )
        investigation_json = gr.JSON(visible=False)
        investigation_markdown = gr.Markdown()
        investigation_table = gr.Dataframe(
            headers=[
                "Recording",
                "Time",
                "ESC-50 SVM",
                "PANNs sound candidates",
                "SVM score",
                "Review status",
            ],
            datatype=["str", "str", "str", "str", "str", "str"],
            label="Event timeline",
            interactive=False,
        )
        agent_steps = gr.JSON(label="Agent tool trace")
        investigate_button.click(
            investigate_for_ui,
            inputs=investigation_audio,
            outputs=[
                investigation_json,
                investigation_markdown,
                investigation_table,
                agent_steps,
            ],
            api_name="investigate_batch",
        )

    with gr.Tab("Evaluation and limits"):
        gr.Markdown(load_metrics_markdown())
        gr.Markdown(
            "The review flags are uncalibrated model-score heuristics, not "
            "safety alerts. Audio is processed for the request and is not saved "
            "by the app. Free ZeroGPU has daily usage limits, queues, and "
            "idle sleep."
        )

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
