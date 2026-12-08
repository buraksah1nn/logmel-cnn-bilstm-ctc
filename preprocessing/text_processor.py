ALPHABET = "abcçdefgğhıijklmnoöprsştuüvyz "
char_to_no={}
no_to_char={}
for idx, ch in enumerate(ALPHABET, start=1):
    char_to_no[ch]=idx
    no_to_char[idx]=ch

def clean_text(text):
    text=text.replace("İ","i")
    text=text.replace("I","ı")
    text=text.lower()
    temiz=""
    for ch in text:
        if(ch in ALPHABET):
            temiz+=ch #noktalama işaretleri eleniyor
    temiz=" ".join(temiz.split())
    return temiz

def text_to_indicates(text):
    temiz=clean_text(text)
    indicate_list=[]
    for ch in temiz:
        indicate_list.append(char_to_no[ch])
    return indicate_list

def indicates_to_text(indices):
    cumle=""
    for indice in indices:
        if(indice in no_to_char):
            cumle+=no_to_char[indice]
    return cumle            

if __name__ == "__main__":
    text1="Evde Macide’yi kendisini bekler buldu."
    text2="IŞIK İSTANBUL'DA!"
    print(clean_text(text1))
    print(clean_text(text2))
    print(text_to_indicates(text1))
    print(text_to_indicates(text2))
    print(indicates_to_text(text1))
    print(indicates_to_text(text2))
