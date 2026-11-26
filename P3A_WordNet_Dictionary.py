# Practical 3(a): WordNet synsets, definitions, examples and antonyms
import nltk
nltk.download("wordnet", quiet=True)
from nltk.corpus import wordnet
print("Synsets:", wordnet.synsets("computer"))
syn = wordnet.synset("computer.n.01")
print("Definition:", syn.definition())
print("Examples:", syn.examples())
print("Antonyms of buy:", wordnet.lemma("buy.v.01.buy").antonyms())
