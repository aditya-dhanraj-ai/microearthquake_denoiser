import streamlit as st
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy import signal

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=7, padding=3),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=7, padding=3),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class UNet1D(nn.Module):
    def __init__(self, in_ch=1, base_ch=16):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base_ch)
        self.pool1 = nn.MaxPool1d(2)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.pool2 = nn.MaxPool1d(2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.pool3 = nn.MaxPool1d(2)
        self.bottleneck = ConvBlock(base_ch * 4, base_ch * 8)
        self.up1 = nn.ConvTranspose1d(base_ch * 8, base_ch * 4, 2, 2)
        self.dec1 = ConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose1d(base_ch * 4, base_ch * 2, 2, 2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up3 = nn.ConvTranspose1d(base_ch * 2, base_ch, 2, 2)
        self.dec3 = ConvBlock(base_ch * 2, base_ch)
        self.out_conv = nn.Conv1d(base_ch, in_ch, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x); p1 = self.pool1(e1)
        e2 = self.enc2(p1); p2 = self.pool2(e2)
        e3 = self.enc3(p2); p3 = self.pool3(e3)
        b = self.bottleneck(p3)
        d1 = self.dec1(torch.cat([self.up1(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), e2], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d2), e1], dim=1))
        return self.out_conv(d3)

@st.cache_resource
def load_model():
    m = UNet1D()
    m.load_state_dict(torch.load("unet_denoiser.pth", map_location="cpu"))
    m.eval()
    return m

def calc_snr(clean, est):
    noise = est - clean
    return 10.0 * np.log10((np.sum(clean**2) + 1e-10) / (np.sum(noise**2) + 1e-10))

st.title("🌋 AI Microearthquake Denoiser (1D U-Net)")
st.write("Deep learning 1D U-Net model to suppress urban and ambient noise from real IRIS seismic waveforms and extract faint microearthquakes.")

model = load_model()
X_val = np.load("X_val.npy")
Y_val = np.load("Y_val.npy")

sample_idx = st.slider("Validation Trace Index", 0, len(X_val)-1, 0)
extra_noise = st.slider("Extra Ambient Noise Level", 0.0, 0.5, 0.0, 0.05)

clean = Y_val[sample_idx, 0]
noisy = X_val[sample_idx, 0] + extra_noise * np.random.randn(3000)

with torch.no_grad():
    inp = torch.tensor(noisy, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    denoised = model(inp).squeeze().numpy()

snr_in = calc_snr(clean, noisy)
snr_out = calc_snr(clean, denoised)

col1, col2, col3 = st.columns(3)
col1.metric("Input SNR", f"{snr_in:.2f} dB")
col2.metric("Denoised SNR", f"{snr_out:.2f} dB")
col3.metric("SNR Improvement", f"+{snr_out - snr_in:.2f} dB")

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(noisy, color="gray", alpha=0.6, label="Noisy Input")
ax.plot(denoised, color="blue", label="UNet Denoised Output")
ax.plot(clean, color="green", alpha=0.5, linestyle="--", label="Clean Ground Truth")
ax.legend()
ax.set_title("Waveform Comparison")
st.pyplot(fig)

f_in, t_in, S_in = signal.spectrogram(noisy, fs=100)
f_out, t_out, S_out = signal.spectrogram(denoised, fs=100)

fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5))
ax1.pcolormesh(t_in, f_in, 10*np.log10(S_in + 1e-10), shading="gouraud")
ax1.set_title("Noisy Spectrogram")
ax2.pcolormesh(t_out, f_out, 10*np.log10(S_out + 1e-10), shading="gouraud")
ax2.set_title("Denoised Spectrogram")
plt.tight_layout()
st.pyplot(fig2)
