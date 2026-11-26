# Practical 6(b): Named Entity Recognition using spaCy
# Install model: py -m spacy download en_core_web_sm
import spacy
nlp = spacy.load("en_core_web_sm")
text = "Sebastian Thrun started working on self-driving cars at Google in 2007."
doc = nlp(text)
print("Entities:")
for ent in doc.ents: print(ent.text, "--", ent.label_)
print("Noun phrases:", [chunk.text for chunk in doc.noun_chunks])
