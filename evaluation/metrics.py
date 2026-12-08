import jiwer
def compute_wer(gercekler, tahminler): return jiwer.wer(gercekler, tahminler)
def compute_cer(gercekler, tahminler): return jiwer.cer(gercekler, tahminler)
if __name__ == "__main__":
	print(compute_wer("bugün hava çok güzel","bugün hava güzel"))
	print(compute_cer("bugün hava çok güzel","bugün hava güzel"))