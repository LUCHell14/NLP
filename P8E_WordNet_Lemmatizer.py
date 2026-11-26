# Practical 8: WordNetLemmatizer
import nltk
nltk.download("wordnet", quiet=True)
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
print("rocks:", lemmatizer.lemmatize("rocks"))
print("corpora:", lemmatizer.lemmatize("corpora"))
print("better (adjective):", lemmatizer.lemmatize("better", pos="a"))
