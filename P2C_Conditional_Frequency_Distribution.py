# Practical 2(c): Conditional Frequency Distribution
import nltk
nltk.download("brown", quiet=True)
from nltk.corpus import brown
from nltk import ConditionalFreqDist
pairs = [(genre, word.lower()) for genre in ["news", "romance"] for word in brown.words(categories=genre)]
cfd = ConditionalFreqDist(pairs)
print("Conditions:", cfd.conditions())
print("Most common news words:", cfd["news"].most_common(15))
print("Most common romance words:", cfd["romance"].most_common(15))
cfd.tabulate(conditions=["news", "romance"], samples=["the", "and", "love", "said"])
