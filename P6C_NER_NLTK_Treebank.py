# Practical 6(c): Named entity chunking with NLTK Treebank corpus
import nltk
nltk.download("treebank", quiet=True)
nltk.download("maxent_ne_chunker_tab", quiet=True)
nltk.download("words", quiet=True)
from nltk.corpus import treebank
from nltk import ne_chunk
sentence = treebank.tagged_sents()[0]
print("Treebank tagged sentence:", sentence)
try:
    tree = ne_chunk(sentence, binary=False)
    print(tree)
    tree.draw()  # Opens a tree window; close it to return to IDLE.
except Exception as error:
    print("NER display error:", error)
