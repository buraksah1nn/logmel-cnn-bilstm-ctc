import torch
from preprocessing.text_processor import no_to_char
def decode_sequence(indices):
    metin = ""
    onceki = None
    for idx in indices:
        if(idx!=onceki and idx!=0 and idx in no_to_char):
            metin+=no_to_char[idx]
        onceki=idx
    return metin
def greedy_decode(logits):
    preds = torch.argmax(logits, dim=-1)
    sonuclar=[]
    for seq in preds:
        sonuclar.append(decode_sequence(seq.tolist()))
    return sonuclar

if __name__ == "__main__":
    print(decode_sequence([1, 1, 0, 17, 17, 0, 17, 6, 6]))