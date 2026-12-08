import os
import numpy as np
import pandas as pd
import torch
from preprocessing.audio_loader import load_audio
from preprocessing.logmel import extract_log_mel
from preprocessing.text_processor import clean_text
from models.cnn_bilstm import CNNBiLSTM
from recognition.decoder import greedy_decode
from evaluation.metrics import compute_cer, compute_wer


def add_noise(waveform, noise_level):
    if noise_level == 0:
        return waveform
    noise = np.random.normal(0, noise_level, waveform.shape)
    noisy = waveform + noise
    max_val = np.max(np.abs(noisy))
    return noisy / max_val if max_val > 0 else noisy


def evaluate_condition(model, device, df, clips_dir, n_mels=40, noise_level=0.0):
    gercekler, tahminler = [], []
    with torch.no_grad():
        for _, row in df.iterrows():
            ses_yolu = os.path.join(clips_dir, row["path"])
            waveform, sr = load_audio(ses_yolu)
            waveform = add_noise(waveform, noise_level)

            log_mel = extract_log_mel(waveform, sr=sr, n_mels=n_mels)
            log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
            x = torch.tensor(log_mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

            logits = model(x)
            tahmin = greedy_decode(logits)[0]
            gercek = clean_text(row["sentence"])

            if gercek:
                gercekler.append(gercek)
                tahminler.append(tahmin)

    return compute_cer(gercekler, tahminler), compute_wer(gercekler, tahminler), gercekler[:3], tahminler[:3]


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_tr = r"common-voice-scripted-speech-27-0-turkis-b14760fe\cv-corpus-27.0-2026-09-11\tr"
    test_tsv = base_tr + r"\test.tsv"
    clips_dir = base_tr + r"\clips"

    df = pd.read_csv(test_tsv, sep="\t").dropna(subset=["path", "sentence"])
    df = df.sample(frac=1, random_state=42).iloc[:200].reset_index(drop=True)

    model = CNNBiLSTM(n_mels=40, num_classes=31, hidden_size=256).to(device)
    model.load_state_dict(torch.load(r"outputs\checkpoints\cnn_bilstm_40mel_25k.pt", map_location=device, weights_only=True))
    model.eval()

    for ad, seviye in [("Temiz Ses", 0.0), ("Hafif Gürültü (0.02)", 0.02), ("Yoğun Gürültü (0.08)", 0.08)]:
        cer, wer, g_ornek, t_ornek = evaluate_condition(model, device, df, clips_dir, n_mels=40, noise_level=seviye)
        print(f"{ad:22s} | CER: {cer:.3f} | WER: {wer:.3f}")
        if seviye == 0.0:
            for g, t in zip(g_ornek, t_ornek):
                print(f"   Gerçek: {g}\n   Tahmin: {t}")