# Environmental Audio Recognition for Surveillance

A Streamlit environmental-sound recognition app and model-training project built around the ESC-50 dataset. The main experiment uses AudioSet-pretrained PANNs CNN14 to extract audio embeddings, followed by an SVM classifier. The app uses the five saved fold classifiers as a probability-averaging ensemble when the PANNs classifier bundle is available; otherwise, it falls back to the included CNN model.

## Results

The PANNs + SVM experiment achieved **92.15% mean accuracy** and **92.01% mean macro F1** under ESC-50's official five-fold protocol. Each of the 2,000 clips is tested exactly once. These numbers average the scores of the individual fold classifiers on their respective held-out folds; they are not an independent evaluation of the probability-averaged app ensemble.

The evaluation report, fold metrics, and aggregate confusion matrix are in `panns_results/`.

## Included

- `app.py` - Streamlit app entrypoint
- `demo_config.py` - class names and prepared demo samples
- `demo_audio/` - 15 prepared demo WAV files
- `demo_images/` - representative demo images
- `models/` - saved CNN fallback models
- `cnn_results.json` - current evaluation metrics displayed by the app
- `cnn_results_final_79.json` - previously reported baseline metrics
- `panns_results/` - PANNs fold metrics, confusion matrix, and Excel report
- `poster/` - project poster in PDF and editable PowerPoint formats
- `PANNS_CNN14_ALGORITHM_AND_ARCHITECTURE.pdf` - PANNs CNN14 architecture documentation

The PANNs SVM bundle (`models/panns_esc50_classifier.joblib`) and extracted feature caches are intentionally not stored in Git. The classifier bundle is about 75 MB and can be recreated by running the PANNs training script below. The ESC-50 audio dataset and pretrained PANNs checkpoint are also not included.

## Retrain the multi-kernel model

Set `ESC50_DIR` to the folder containing the ESC-50 `meta` and `audio` directories, then run:

```powershell
$env:ESC50_DIR = "C:\path\to\ESC-50"
python esc50_cnn_train.py
```

The script runs five-fold evaluation with a separate validation split for early stopping, writes updated metrics to `cnn_results.json`, and saves the deployment model to `models/final_demo_model_best.keras`. The Streamlit app loads that model automatically. The checked-in model and metrics remain unchanged until training completes. Compare the new cross-validation metrics with the old baseline before claiming an improvement; the architecture alone does not guarantee higher accuracy.

## Train an ESC-50 classifier with mHuBERT-147

This is a separate alternative to the 2D CNN. It loads the pretrained mHuBERT encoder, extracts frozen features from mono 16 kHz audio using temporal mean-and-standard-deviation pooling, and evaluates scaled logistic-regression and RBF-SVM classifiers. Hyperparameters are selected within the training folds before each held-out ESC-50 fold is scored. It does not fine-tune mHuBERT or replace the CNN in the Streamlit app.

Install dependencies in your project environment and point to the ESC-50 root folder:

```powershell
python -m pip install -r requirements.txt
$env:ESC50_DIR = "C:\path\to\ESC-50"
python mhubert_esc50_train.py
```

The dataset folder must contain `meta\esc50.csv` and `audio\`. The first run downloads the pretrained checkpoint and extracts all audio features; later runs reuse the cached features in `mhubert_results\`. If you ran an older version that used mean-only pooling, the new feature format is detected and extracted again automatically. Use `python mhubert_esc50_train.py --batch-size 1` if memory is limited, or add `--recompute-features` to force a fresh extraction. The script writes cross-validation metrics to `mhubert_results\esc50_mhubert_metrics.json` and the final all-data classifier to `models\mhubert_esc50_classifier.joblib`.

The mHuBERT-147 checkpoint is licensed CC-BY-NC-SA-4.0. Review its terms before redistributing or using it commercially. Evaluate this speech-pretrained encoder on environmental sounds rather than assuming it will outperform the CNN.

## Evaluate AudioSet-pretrained PANNs on ESC-50 and run the ensemble app

PANNs CNN14 is pretrained for AudioSet audio-event classification. This experiment extracts its 2048-dimensional clip embeddings from mono 32 kHz audio, then trains five linear/RBF SVM classifiers using ESC-50's official five folds. Each fold trains on 32 clips and tests on 8 clips per class. The test folds are disjoint, so every clip is tested exactly once. Individual confusion matrices and their summed matrix are saved. The app uses the five saved models as an ensemble by averaging their class probabilities. PANNs itself is not fine-tuned.

For the detailed CNN14 architecture, SVM workflow, fold protocol, and measured results, see [PANNS_CNN14_ALGORITHM_AND_ARCHITECTURE.md](./PANNS_CNN14_ALGORITHM_AND_ARCHITECTURE.md).

Install the requirements, set the ESC-50 root folder, and run:

```powershell
python -m pip install -r requirements.txt
$env:ESC50_DIR = "C:\path\to\ESC-50"
python panns_esc50_train.py --batch-size 2
```

The first run downloads the AudioSet checkpoint (about 320 MB) and extracts embeddings for all clips; subsequent runs reuse `panns_results\esc50_panns_cnn14_embeddings.npy`. Reduce the batch size to 1 if memory is limited, or use `--recompute-features` to extract again. Re-run the script to evaluate the official folds and save the five fold models; cached embeddings are reused. Metrics are saved to `panns_results\esc50_panns_metrics.json`, the summed confusion matrix to `panns_results\esc50_panns_confusion_matrix.csv`, and the five SVMs to `models\panns_esc50_classifier.joblib`. Fold metrics are from each model's own held-out fold; they are not an evaluation of the five-model app ensemble, which averages probabilities at inference. If the ensemble file exists, Streamlit prefers it over the CNN; the PANNs checkpoint must also be present in `%USERPROFILE%\panns_data`.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment

Push this folder to a GitHub repository and deploy it on Streamlit Community Cloud with:

- Repository: your GitHub repo
- Branch: `main`
- Entrypoint file: `app.py`
