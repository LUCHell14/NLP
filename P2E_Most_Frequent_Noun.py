# Practical 2(e): Find the most frequent noun
import nltk
from collections import Counter
nltk.download("punkt", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)
text = "Nick likes football. Nick plays cricket. Football and cricket are sports."
tokens = nltk.word_tokenize(text)
tagged = nltk.pos_tag(tokens)
print("POS tagged words:", tagged)
nouns = [word for word, tag in tagged if tag in ("NN", "NNS", "NNP", "NNPS")]
print("Nouns:", nouns)
print("Most frequent noun:", Counter(nouns).most_common(1))
