import numpy as np
import librosa as lb
def load_audio(dosya_yolu,sample_frequency=16000):
    waveform,sr=lb.load(dosya_yolu,sr=sample_frequency)
    max_abs_waveform=np.max(np.abs(waveform))
    if(max_abs_waveform>0):
        normalization_waveform=waveform/max_abs_waveform
    else:
        normalization_waveform=waveform
    return  normalization_waveform,sr
if __name__ == "__main__": #test 
    normalize_waveform,sr=load_audio(r'C:\Users\...')
    print(normalize_waveform,sr)
    print(len(normalize_waveform)/sr)
    print(np.max(normalize_waveform),np.min(normalize_waveform))

