# Practical 8: RegexpStemmer
from nltk.stem import RegexpStemmer
stemmer = RegexpStemmer(r"ing$|s$|e$|able$", min=4)
print("writing ->", stemmer.stem("writing"))
