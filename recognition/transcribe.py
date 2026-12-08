import torch
from preprocessing.audio_loader import load_audio
from preprocessing.logmel import extract_log_mel
from models.cnn_bilstm import CNNBiLSTM
from recognition.decoder import greedy_decode


def load_trained_model(model_yolu, n_mels=40, hidden_size=128, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNBiLSTM(n_mels=n_mels, num_classes=31, hidden_size=hidden_size).to(device)
    model.load_state_dict(torch.load(model_yolu, map_location=device, weights_only=True))
    model.eval()
    return model, device


def transcribe_audio(ses_yolu, model, device, n_mels=40):
    waveform, sr = load_audio(ses_yolu)
    log_mel = extract_log_mel(waveform, sr=sr, n_mels=n_mels)

    # Eğitimdekiyle aynı Z-score normalizasyonu
    log_mel_norm = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)

    # (n_mels, T) -> (1, 1, n_mels, T)
    x = torch.tensor(log_mel_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        metin = greedy_decode(logits)[0]

    return metin, waveform, sr, log_mel


if __name__ == "__main__":
    model_yolu = r"outputs\checkpoints\cnn_bilstm_40mel.pt"
    ornek_ses = r"C:\Users\..."

    model, device = load_trained_model(model_yolu, n_mels=40)
    tahmin, _, _, _ = transcribe_audio(ornek_ses, model, device, n_mels=40)
    print("Gerçek : neler oluyor bilmiyorum")
    print("Tahmin :", tahmin)