import os
import sys
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import librosa.display
import streamlit as st


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recognition.transcribe import load_trained_model, transcribe_audio

st.set_page_config(page_title="Ses Analizi ve Metne Dönüştürme", layout="centered")
st.title("Log-Mel Tabanlı Ses Analizi ve CNN-BiLSTM-CTC")
st.caption("Sinyaller ve Sistemler Dönem Projesi — Konuşma Tanıma Sistemi")

MODEL_SECENEKLERI = {
    "80 Mel — Final (25k, h=256)": (r"outputs\checkpoints\cnn_bilstm_80mel_25k.pt", 80, 256),
    "40 Mel — Final (25k, h=256)": (r"outputs\checkpoints\cnn_bilstm_40mel_25k.pt", 40, 256),
}

secim = st.radio("Kullanılacak Model:", list(MODEL_SECENEKLERI.keys()), horizontal=True)
model_yolu, mel_secimi, hidden_secimi = MODEL_SECENEKLERI[secim]


@st.cache_resource
def get_model(path, n_mels, hidden_size):
    return load_trained_model(path, n_mels=n_mels, hidden_size=hidden_size)




yuklenen_dosya = st.file_uploader("Ses dosyanızı yükleyin (.wav veya .mp3)", type=["wav", "mp3"])

if yuklenen_dosya is not None:
    st.audio(yuklenen_dosya)

    if st.button("Ses Dosyasını Metne Dönüştür", type="primary"):
        if not os.path.exists(model_yolu):
            st.error(f"Model dosyası bulunamadı: {model_yolu}")
        else:
            uzanti = os.path.splitext(yuklenen_dosya.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=uzanti) as tmp:
                tmp.write(yuklenen_dosya.read())
                gecici_yol = tmp.name

            try:
                with st.spinner("Ses analiz ediliyor ve metne dönüştürülüyor..."):
                    model, device = get_model(model_yolu, mel_secimi, hidden_secimi)
                    tahmin, waveform, sr, log_mel = transcribe_audio(gecici_yol, model, device, n_mels=mel_secimi)

                st.subheader("Tanınan Metin")
                st.success(tahmin if tahmin else "(Boş çıktı)")


                st.download_button(
                    label="Metni .txt Olarak İndir",
                    data=tahmin,
                    file_name="taninan_metin.txt",
                    mime="text/plain"
                )


                st.subheader("Sinyal Analizi Grafikleri")
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6))

                t = np.arange(len(waveform)) / sr
                ax1.plot(t, waveform)
                ax1.set_title("Genlik - Zaman Grafiği (16 kHz, Normalize)")
                ax1.set_xlabel("Zaman (s)")
                ax1.set_ylabel("Genlik")

                img = librosa.display.specshow(log_mel, sr=sr, hop_length=160, x_axis="time", y_axis="mel", ax=ax2)
                ax2.set_title(f"Log-Mel Spektrogramı ({mel_secimi} Mel Bandı)")
                fig.colorbar(img, ax=ax2, format="%+2.0f dB")

                plt.tight_layout()
                st.pyplot(fig)
            finally:
                if os.path.exists(gecici_yol):
                    os.remove(gecici_yol)