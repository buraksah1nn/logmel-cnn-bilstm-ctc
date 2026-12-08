#Burada artık ses resmine çevirip cnn'e vereceğimiz çıktıyı oluşturuyoruz
import numpy as np
import librosa as lb
import librosa.display 
import matplotlib.pyplot as plt
from preprocessing.audio_loader import load_audio
def extract_log_mel(waveform,sr=16000,n_fft=400,hop_length=160,n_mels=80):
    nel_spec=lb.feature.melspectrogram(y=waveform,sr=sr,n_fft=n_fft,hop_length=hop_length,n_mels=n_mels)
    return lb.power_to_db(nel_spec,ref=np.max)

if __name__ == "__main__":
    waveform,sr=load_audio(r'C:\Users...')
    log_mel=extract_log_mel(waveform,sr=sr)
    lb.display.specshow(log_mel,sr=sr, hop_length=160, x_axis="time", y_axis="mel")
    plt.colorbar(format="%+2.0f dB")
    plt.show()