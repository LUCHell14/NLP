# Practical 7(a): Define CFG and analyze a sentence using ChartParser
import nltk
from nltk.tokenize import word_tokenize
grammar = nltk.CFG.fromstring("""
S -> VP
VP -> V NP
NP -> Det N
Det -> 'that'
N -> 'flight'
V -> 'Book'
""")
sentence = "Book that flight"
tokens = word_tokenize(sentence)
print("Tokens:", tokens)
parser = nltk.ChartParser(grammar)
for tree in parser.parse(tokens):
    print(tree)
    tree.draw()
