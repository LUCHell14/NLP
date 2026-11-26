# Practical 3(b): Lemmas, hyponyms and hypernyms
import nltk
nltk.download("wordnet", quiet=True)
from nltk.corpus import wordnet
syn = wordnet.synset("computer.n.01")
print("Lemmas:", syn.lemma_names())
print("Lemma objects:", syn.lemmas())
print("Hyponyms:", [l.name() for s in syn.hyponyms() for l in s.lemmas()][:30])
print("Hypernyms:", [l.name() for s in syn.hypernyms() for l in s.lemmas()])
