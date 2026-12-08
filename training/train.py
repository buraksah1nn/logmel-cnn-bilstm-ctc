import torch
from evaluation.metrics import compute_wer, compute_cer
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from training.dataset import SpeechDataset, collate_fn
from models.cnn_bilstm import CNNBiLSTM
from recognition.decoder import greedy_decode
from preprocessing.text_processor import indicates_to_text

def train_one_epoch(model,loader,criterion,optimizer,device):
    model.train()
    toplam_loss=0.0
    for mels, targets, input_lengths, target_lengths in loader:
        mels = mels.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        logits = model(mels)
        log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        toplam_loss += loss.item()
    return toplam_loss / len(loader)
def validate(model, loader, criterion, device):
    model.eval()
    toplam_loss = 0.0
    tum_gercekler = []
    tum_tahminler = []

    with torch.no_grad():
        for mels, targets, input_lengths, target_lengths in loader:
            mels = mels.to(device)
            targets = targets.to(device)

            logits = model(mels)
            log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            toplam_loss += loss.item()

            tahminler = greedy_decode(logits)
            for j in range(len(tahminler)):
                gercek = indicates_to_text(targets[j, :target_lengths[j]].tolist())
                if gercek:
                    tum_gercekler.append(gercek)
                    tum_tahminler.append(tahminler[j])

    val_cer = compute_cer(tum_gercekler, tum_tahminler)
    val_wer = compute_wer(tum_gercekler, tum_tahminler)
    return toplam_loss / len(loader), val_cer, val_wer, tum_gercekler[0], tum_tahminler[0]


if __name__ == "__main__":
    N_MELS = 80  # 40 Mel deneyi için burayı 40 yapman yeterli!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eğitim cihazı: {device} | N_MELS: {N_MELS}")

    base_tr = r"C:\Users\..."
    train_tsv = base_tr + r"\train.tsv"
    dev_tsv = base_tr + r"\dev.tsv"
    clips_dir = base_tr + r"\clips"
    kayit_yolu = r"outputs\checkpoints\cnn_bilstm_80mel_25k.pt"

    train_ds = SpeechDataset(train_tsv, clips_dir, n_mels=N_MELS, max_samples=25000)
    val_ds = SpeechDataset(dev_tsv, clips_dir, n_mels=N_MELS, max_samples=1000)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)

    model = CNNBiLSTM(n_mels=N_MELS, num_classes=31, hidden_size=256).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    epochs = 20
    best_val_cer  = float("inf")

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_cer, val_wer, gercek, tahmin = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | CER: {val_cer:.3f} | WER: {val_wer:.3f}")
        print(f"  Gerçek : {gercek}")
        print(f"  Tahmin : {tahmin}")

        if val_cer < best_val_cer:
            best_val_cer = val_cer
            torch.save(model.state_dict(), kayit_yolu)
            print("  -> En iyi model kaydedildi!")