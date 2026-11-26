# Practical 4(f): Tokenization using Gensim
# Install: py -m pip install gensim
from gensim.utils import tokenize
text = "I love to study Natural Language Processing in Python."
print(list(tokenize(text)))
