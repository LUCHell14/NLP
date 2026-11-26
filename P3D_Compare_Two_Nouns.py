# Practical 3(d): Compare two nouns using WordNet path similarity
import nltk
nltk.download("wordnet", quiet=True)
from nltk.corpus import wordnet
word1, word2 = "football", "soccer"
for s1 in wordnet.synsets(word1):
    for s2 in wordnet.synsets(word2):
        print(s1.name(), "vs", s2.name(), "similarity:", s1.path_similarity(s2))
