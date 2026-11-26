# Practical 2(g): DefaultTagger, RegexpTagger and UnigramTagger
import nltk
nltk.download("treebank", quiet=True)
from nltk.tag import DefaultTagger, RegexpTagger, UnigramTagger
from nltk.corpus import treebank
sentence = ["Hello", "world", "123", "running", "quickly"]
default_tagger = DefaultTagger("NN")
print("DefaultTagger:", default_tagger.tag(sentence))
patterns = [(r"^[0-9]+$", "CD"), (r".*ing$", "VBG"), (r".*ly$", "RB"), (r".*", "NN")]
regex_tagger = RegexpTagger(patterns)
print("RegexpTagger:", regex_tagger.tag(sentence))
train = treebank.tagged_sents()[:3000]
unigram = UnigramTagger(train)
print("UnigramTagger:", unigram.tag(treebank.sents()[0]))
