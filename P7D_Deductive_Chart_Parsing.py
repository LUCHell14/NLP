# Practical 7(d): Deductive chart parsing using CFG
import nltk
from nltk.tokenize import word_tokenize
grammar = nltk.CFG.fromstring("""
S -> NP VP
PP -> P NP
NP -> Det N | Det N PP | 'I'
VP -> V NP | VP PP
Det -> 'a' | 'my'
N -> 'bird' | 'balcony'
V -> 'saw'
P -> 'in'
""")
sentence = "I saw a bird in my balcony"
tokens = word_tokenize(sentence)
print("Tokens:", tokens)
for tree in nltk.ChartParser(grammar).parse(tokens):
    print(tree)
    tree.draw()
