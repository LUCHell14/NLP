# Practical 8: SnowballStemmer
from nltk.stem import SnowballStemmer
stemmer = SnowballStemmer("english")
print("writing ->", stemmer.stem("writing"))
