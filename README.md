# Log-Mel Tabanlı Ses Analizi ve CNN-BiLSTM-CTC ile Türkçe Konuşma Tanıma

Karadeniz Teknik Üniversitesi Bilgisayar Mühendisliği **Sinyaller ve Sistemler** dersi dönem projesi kapsamında geliştirilmiş, Türkçe ses kayıtlarını sıfırdan eğitilen derin öğrenme modeliyle metne dönüştüren sistem.

## Proje Özeti

Sistem, ses sinyallerini 16 kHz mono formata dönüştürdükten sonra STFT ve Mel filtre bankası kullanarak **Log-Mel spektrogram** özniteliklerini çıkarır. Ardından PyTorch ile sıfırdan tanımlanan **CNN + 2 katmanlı BiLSTM + CTC** mimarisi üzerinden karakter düzeyinde tahmin üretir. Eğitim ve doğrulama aşamalarında **Mozilla Common Voice 27.0 (Türkçe)** veri seti kullanılmıştır.

## Klasör Yapısı

```text
cnn_bilstm_ctc/
├── preprocessing/
│   ├── audio_loader.py     # 16 kHz mono yükleme ve genlik normalizasyonu
│   ├── logmel.py           # STFT + Mel filtre bankası + Log-Mel dönüşümü
│   └── text_processor.py   # Türkçe karakter temizleme ve 31 sınıflı CTC alfabesi
├── models/
│   └── cnn_bilstm.py       # 2x Conv2d + BatchNorm + MaxPool + 2 katmanlı BiLSTM
├── training/
│   ├── dataset.py          # Common Voice Dataset (RAM cache + Z-score) ve collate_fn
│   └── train.py            # CTCLoss, AdamW, ReduceLROnPlateau ile eğitim döngüsü
├── recognition/
│   ├── decoder.py          # Greedy CTC decoder
│   └── transcribe.py       # Eğitilmiş modelle tek dosya çıkarımı
├── evaluation/
│   ├── metrics.py          # CER ve WER hesaplama (jiwer)
│   └── run_experiments.py  # Temiz ve gürültülü test (σ=0.02, σ=0.08) deneyleri
├── interface/
│   └── app.py              # Streamlit web arayüzü (dalga formu, Log-Mel, metin çıktısı)
└── outputs/
    └── checkpoints/        # Final 40 Mel ve 80 Mel (25k) eğitilmiş model ağırlıkları
```

## Deney Sonuçları

Eğitimler NVIDIA GeForce RTX 4050 Laptop GPU (6 GB) üzerinde yapılmıştır.

| Deney | Veri Sayısı | Mel Bandı | Hidden Size | Val Loss | CER | WER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Başlangıç (sıralı, dropout yok) | 3.000 | 80 | 128 | 2.5498 | 0.614 | 0.998 |
| Karıştırılmış + Dropout (0.3) | 8.000 | 80 | 128 | 1.3628 | 0.356 | 0.937 |
| Karıştırılmış + Dropout (0.3) | 8.000 | 40 | 128 | 1.3283 | 0.350 | 0.925 |
| Final 40 Mel + LR Scheduler | 25.000 | 40 | 256 | 0.9945 | 0.244 | 0.775 |
| Final 80 Mel + LR Scheduler | 25.000 | 80 | 256 | 1.0075 | 0.249 | 0.793 |

**Gürültü Dayanıklılığı (200 görülmemiş `test.tsv` örneği, 40 Mel 25k modeli):**
- Temiz ses: CER `0.312`
- Hafif Gauss gürültüsü (`σ = 0.02`): CER `0.472`
- Yoğun Gauss gürültüsü (`σ = 0.08`): CER `0.668`

> **Not:** Model yalnızca akustik düzeyde (dil modeli / beam search olmadan) greedy CTC çözümüyle çalıştığı için özellikle nadir kelimelerde harf düzeyinde ufak hatalar (ör. *açım* → *açın*) görülebilmektedir.

## Kurulum ve Çalıştırma

### 1. Ortamı Hazırlama
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
*(GPU ile çalıştırmak için PyTorch'un CUDA destekli sürümünü [pytorch.org](https://pytorch.org/) üzerinden kurmanız gerekir.)*

### 2. Web Arayüzünü Başlatma
Repoda final 25k model ağırlıkları (`outputs/checkpoints/`) bulunduğu için veri setini indirmeden doğrudan arayüzü açıp `.wav` veya `.mp3` dosyası test edebilirsiniz:
```bash
streamlit run interface/app.py
```

### 3. Modeli Yeniden Eğitmek İçin
Mozilla Common Voice Türkçe veri setini indirip proje köküne çıkardıktan sonra `training/train.py` içindeki `base_tr` yolunu veri seti klasörünüze göre güncelleyip çalıştırabilirsiniz:
```bash
python -m training.train
```
