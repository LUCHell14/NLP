# Practical 3(e): Add/remove stop words using NLTK, Gensim and spaCy
# Install: py -m pip install nltk gensim spacy
# spaCy model: py -m spacy download en_core_web_sm
import nltk
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
text = "Yashesh likes to play football, however he is not too fond of tennis."
tokens = word_tokenize(text)
stop = set(stopwords.words("english"))
print("NLTK default:", [w for w in tokens if w.lower() not in stop])
stop.add("play"); stop.discard("not")
print("NLTK modified:", [w for w in tokens if w.lower() not in stop])
try:
    from gensim.parsing.preprocessing import STOPWORDS
    print("Gensim default:", [w for w in tokens if w.lower() not in STOPWORDS])
    custom = set(STOPWORDS) | {"likes", "play"}
    custom.discard("not")
    print("Gensim modified:", [w for w in tokens if w.lower() not in custom])
except Exception as e:
    print("Gensim section skipped:", e)
try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    nlp.Defaults.stop_words.add("play")
    nlp.Defaults.stop_words.discard("not")
    print("spaCy modified:", [w for w in tokens if w.lower() not in nlp.Defaults.stop_words])
except Exception as e:
    print("spaCy section skipped. Install model using: py -m spacy download en_core_web_sm", e)
