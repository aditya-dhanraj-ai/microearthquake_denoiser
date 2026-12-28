# AI Microearthquake Denoiser (ObsPy + PyTorch 1D U-Net)

End-to-end deep learning pipeline to remove urban/traffic/wind noise from 3-component seismic waveforms and recover faint microearthquakes (M 0.5–2.5).

## Pipeline
1. `src/1_fetch_data.py` — Downloads real high-SNR event waveforms and ambient noise traces from IRIS FDSN (100 Hz, 30 s = 3000 samples, bandpass 1–20 Hz) and normalizes them.
2. `src/2_prepare_dataset.py` — Mixes real events with real noise at random SNRs (-5 dB to +10 dB) to create 1000 noisy-clean pairs (`800 train`, `200 val`, shape `(N, 1, 3000)`).
3. `src/3_unet_model.py` — 1D U-Net encoder-decoder with skip connections (Conv1d, BatchNorm1d, ReLU, MaxPool1d, ConvTranspose1d), 364,337 parameters.
4. `src/4_train.py` — Trains with HuberLoss + Adam optimizer; saves `models/unet_denoiser.pth` and `models/loss_curve.png`.
5. `src/5_evaluate.py` — Computes Input vs Output SNR (dB), MSE, and plots waveform comparison.
6. `app.py` — Interactive Streamlit web app showing Before vs After waveforms, spectrograms, and SNR improvement.

## Results (Real IRIS Validation Set)
- **Mean Input SNR:** 3.22 dB
- **Mean Output SNR:** 6.51 dB
- **Average SNR Gain:** +3.29 dB
- **Validation MSE:** 0.011962

## Run Locally / Streamlit
```bash
pip install -r requirements.txt
streamlit run app.py
