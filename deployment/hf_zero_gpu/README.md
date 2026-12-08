---
title: NeuroSound Acoustic Investigation
emoji: 🔊
colorFrom: green
colorTo: purple
sdk: gradio
python_version: 3.10.13
sdk_version: 5.29.0
app_file: app.py
startup_duration_timeout: 1h
---

# NeuroSound Acoustic Investigation

Environmental sound recognition with the project's AudioSet-pretrained PANNs
CNN14 embeddings and ESC-50-trained five-model SVM ensemble.

The app supports five-second WAV predictions and batch investigations of up to
three WAV recordings per run (30 seconds and 25 MB per recording). Each
five-second window reports up to five PANNs CNN14 AudioSet sound candidates
scoring at least 10%, alongside the trained ESC-50 SVM prediction. Results are
grouped into timestamped events and can be downloaded as PDF or CSV in the
React app. Each event is shown with its recording/time range, model label,
available category reference image, insight cards, and top-five scores from
that event's model. Select multiple recordings together or add them in separate
picker actions. The React app can also record a microphone WAV for up to 30
seconds; microphone access requires HTTPS or localhost. Category images are
references, not generated evidence. Candidates are not source-separated audio
or guaranteed detections.
The investigation is a bounded, deterministic workflow; it does not call an LLM
or retain uploaded audio. Review flags are uncalibrated model-score heuristics,
not safety alerts.

This Space downloads the PANNs checkpoint from the URL configured in
`panns_assets.py` during startup. The uploaded audio is processed in memory and is
not stored by the application. Free ZeroGPU usage has daily limits and can queue
or sleep when idle.
