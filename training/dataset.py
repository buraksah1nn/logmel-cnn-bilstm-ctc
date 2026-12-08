import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from preprocessing.audio_loader import load_audio
from preprocessing.logmel import extract_log_mel
from preprocessing.text_processor import text_to_indicates
from torch.utils.data import Dataset, DataLoader

class SpeechDataset(Dataset):
    def __init__(self, tsv_path, clips_dir, n_mels=80, max_samples=None):
        df = pd.read_csv(tsv_path, sep="\t")
        df = df.dropna(subset=["path", "sentence"]).reset_index(drop=True)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        if max_samples is not None:
            df = df.iloc[:max_samples]
        self.df = df
        self.clips_dir = clips_dir
        self.n_mels = n_mels
        self.cache={}
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if idx in self.cache:
            return self.cache[idx]

        row = self.df.iloc[idx]
        ses_yolu = os.path.join(self.clips_dir, row["path"])
        waveform, sr = load_audio(ses_yolu)
        log_mel = extract_log_mel(waveform, sr=sr, n_mels=self.n_mels)

        # Z-score normalizasyonu: ortalama 0, standart sapma 1 -> model çok daha hızlı öğrenir
        log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)

        hedef = text_to_indicates(row["sentence"])
        sonuc = (torch.tensor(log_mel, dtype=torch.float32), torch.tensor(hedef, dtype=torch.long))
        self.cache[idx] = sonuc
        return sonuc

def collate_fn(batch):
        # 1) Her örneğin CNN sonrası gerçek zaman uzunluğu (// 4) ve gerçek harf sayısı
    input_lengths = torch.tensor([mel.shape[1] // 4 for mel, _ in batch], dtype=torch.long)
    target_lengths = torch.tensor([len(hedef) for _, hedef in batch], dtype=torch.long)

    # 2) Paketteki en uzun ses ve en uzun metin boyutu
    n_mels = batch[0][0].shape[0]
    max_time = max(mel.shape[1] for mel, _ in batch)
    max_target = max(len(hedef) for _, hedef in batch)

    # 3) Sıfır dolu kutuları aç: (Batch, 1, n_mels, max_time) ve (Batch, max_target)
    padded_mels = torch.zeros(len(batch), 1, n_mels, max_time)
    padded_targets = torch.zeros(len(batch), max_target, dtype=torch.long)

    # 4) Her örneği sol baştan kutunun içine yerleştir (sağ taraf 0/padding kalır)
    for i, (mel, hedef) in enumerate(batch):
        padded_mels[i, 0, :, :mel.shape[1]] = mel
        padded_targets[i, :len(hedef)] = hedef
    return padded_mels, padded_targets, input_lengths, target_lengths

if __name__ == "__main__":
    clips_dir=r'C:\Users\...'
    tsv_path=r'C:\Users\...'
    ds = SpeechDataset(tsv_path,clips_dir,max_samples=10)
    log_mel, hedef = ds[0]
    print(len(ds), log_mel.shape, hedef.shape)
    loader = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate_fn)
    mels, targets, in_lens, tar_lens = next(iter(loader))
    print("Mels:", mels.shape, "Targets:", targets.shape)
    print("Input lens:", in_lens, "Target lens:", tar_lens)