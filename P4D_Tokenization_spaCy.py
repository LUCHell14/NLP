# Practical 4(d): Tokenization using spaCy
# Install model: py -m spacy download en_core_web_sm
import spacy
nlp = spacy.blank("en")
text = "I love to study Natural Language Processing in Python."
doc = nlp(text)
print([token.text for token in doc])
