# Practical 4(c): Tokenization using NLTK
import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import word_tokenize, sent_tokenize
text = "I love to study Natural Language Processing in Python. It is interesting!"
print("Word tokens:", word_tokenize(text))
print("Sentence tokens:", sent_tokenize(text))
