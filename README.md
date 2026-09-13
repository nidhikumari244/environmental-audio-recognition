<div align="center">

# 🔊 Environmental Audio Recognition for Surveillance

**A CNN-based environmental sound classification system trained on the ESC-50 dataset, deployed as an interactive Streamlit app.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Librosa](https://img.shields.io/badge/Librosa-Audio%20Processing-blue?style=flat-square)

[🚀 Live Demo](https://environmental-audio-recognition-nidhi.streamlit.app/)

</div>

---

## 📌 Overview

This project classifies environmental sounds — useful for surveillance and monitoring applications — using a Convolutional Neural Network trained on **log-mel spectrograms** extracted from raw audio. It's deployed as a Streamlit web app that supports real-time audio prediction on both uploaded and prepared demo samples.

## 📈 Results

| Model | Accuracy |
|---|---|
| SVM Baseline | 40% |
| **CNN (this project)** | **79.45%** |

The CNN model nearly doubled the baseline accuracy by learning directly from log-mel spectrogram representations instead of hand-crafted features.

## 🗂️ Project Structure

```
├── app.py                     # Streamlit app entrypoint
├── demo_config.py             # Class names and prepared demo samples
├── demo_audio/                # 15 prepared demo WAV files
├── demo_images/                # Representative demo images
├── models/                     # Saved Keras model files
├── cnn_results_final_79.json   # Final evaluation results (used in report/presentation)
└── requirements.txt             # Python dependencies
```

## 🧠 How It Works

1. Raw audio (WAV) is converted into a **log-mel spectrogram** using Librosa.
2. The spectrogram is fed into a trained CNN (Keras) for classification.
3. The predicted sound class and confidence score are displayed in the Streamlit UI.
4. Users can either upload their own audio or try one of the 15 bundled demo samples.

## 💻 Local Setup

```bash
# Clone the repository
git clone https://github.com/nidhikumari244/environmental-audio-recognition.git
cd environmental-audio-recognition

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will be available at `http://localhost:8501`.

## ☁️ Deployment

This app is deployed on **Streamlit Community Cloud**:

- Repository: this repo
- Branch: `main`
- Entrypoint file: `app.py`

To deploy your own copy: push this folder to a GitHub repo, then connect it on [share.streamlit.io](https://share.streamlit.io) with the settings above.

## 📊 Dataset

Trained on the **[ESC-50](https://github.com/karolpiczak/ESC-50)** (Environmental Sound Classification) dataset — 2,000 labeled environmental audio recordings across 50 classes.

## 🔮 Future Improvements

- Expand beyond ESC-50 to include more surveillance-specific sound classes (glass breaking, alarms, footsteps)
- Add real-time microphone input support instead of file upload only
- Experiment with transformer-based audio models (e.g., AST, Wav2Vec) for comparison

## 👩‍💻 Author

**Nidhi Kumari**
[LinkedIn](https://www.linkedin.com/in/nidhi-kumari-k241228/) · [GitHub](https://github.com/nidhikumari244) · nidhigupta2462@gmail.com
