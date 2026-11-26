# Practical 6(a): Sentence/word tokenization, POS tagging and chunking
import nltk
for p in ["punkt", "punkt_tab", "averaged_perceptron_tagger_eng", "maxent_ne_chunker_tab", "words"]: nltk.download(p, quiet=True)
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk import pos_tag, RegexpParser
text = "Barack Obama visited New York. He enjoys natural language processing."
for sentence in sent_tokenize(text):
    words = word_tokenize(sentence)
    tagged = pos_tag(words)
    print("Sentence:", sentence)
    print("Words:", words)
    print("POS tags:", tagged)
    grammar = r"NP: {<DT>?<JJ>*<NN.*>+}"
    print("Chunks:", RegexpParser(grammar).parse(tagged))
