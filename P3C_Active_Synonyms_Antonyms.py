# Practical 3(c): Synonyms and antonyms of active using WordNet
import nltk
nltk.download("wordnet", quiet=True)
from nltk.corpus import wordnet
word = "active"
synonyms, antonyms = set(), set()
for syn in wordnet.synsets(word):
    for lemma in syn.lemmas():
        synonyms.add(lemma.name())
        for ant in lemma.antonyms():
            antonyms.add(ant.name())
print("Synonyms:", sorted(synonyms))
print("Antonyms:", sorted(antonyms))
