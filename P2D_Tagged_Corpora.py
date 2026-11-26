# Practical 2(d): Sentence and word tokenization; tagged corpus methods
import nltk
nltk.download("treebank", quiet=True)
from nltk.corpus import treebank
print("First tagged sentence:")
print(treebank.tagged_sents()[0])
print("First tagged words:")
print(treebank.tagged_words()[:20])
print("First sentence words:")
print(treebank.sents()[0])
