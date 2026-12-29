# 🌋 AI Microearthquake Denoiser (ObsPy + PyTorch 1D U-Net)

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![ObsPy](https://img.shields.io/badge/ObsPy-Seismology-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-red)

🔗 **Live Demo (Streamlit):** [Launch Web App](https://microearthquakedenoiser-fqekuzuhawwanshsbqcyuo.streamlit.app/)
*(Note: On free Streamlit Cloud, the app may enter sleep mode after inactivity—simply open the link and click "Yes, get this app back up!" to wake it.)*


---

📄 **Research Preprint (Zenodo):** [10.5281/zenodo.25760324](https://doi.org/10.5281/zenodo.25760324)



## 📌 Overview
End-to-end deep learning pipeline to remove urban, traffic, and wind noise from seismic waveforms and recover faint microearthquakes using **real IRIS FDSN waveforms**.

---

## 📊 Results (Real IRIS Validation Set)

| Metric | Value |
|---|---|
| Mean Input SNR | 3.22 dB |
| Mean Output SNR | 6.51 dB |
| **Average SNR Gain** | **+3.29 dB** |
| Validation MSE | 0.011962 |
| Model Parameters | 364,337 |
| Dataset Pairs | 1,000 (800 Train / 200 Val) |

---

## 🧠 Pipeline & Architecture

1. **Data Fetching (`src/1_fetch_data.py`)** — Real seismic events & ambient noise from IRIS FDSN (100 Hz, 30s = 3000 samples, bandpass 1–20 Hz).
2. **Dataset Prep (`src/2_prepare_dataset.py`)** — Mixes real events + noise at random SNR (-5 dB to +10 dB), shape `(N, 1, 3000)`.
3. **1D U-Net (`src/3_unet_model.py`)** — Encoder-Decoder with skip connections (`Conv1d`, `BatchNorm1d`, `ReLU`, `MaxPool1d`, `ConvTranspose1d`).
4. **Training (`src/4_train.py`)** — HuberLoss + Adam, saves best model to `unet_denoiser.pth`.
5. **Evaluation (`src/5_evaluate.py`)** — Computes Input vs Denoised SNR (dB) and MSE.
6. **Web App (`app.py`)** — Streamlit dashboard with waveform & spectrogram comparison.

---

## 🖼️ Visual Results
![Loss Curve](loss_curve.png)
![Evaluation Comparison](eval_comparison.png)

---

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
