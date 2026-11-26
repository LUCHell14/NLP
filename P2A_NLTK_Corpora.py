# Practical 2(a): Study Brown, Inaugural, Reuters and UDHR corpora
import nltk
for package in ["brown", "inaugural", "reuters", "udhr"]:
    nltk.download(package, quiet=True)
from nltk.corpus import brown, inaugural, reuters, udhr
print("Brown file IDs:", brown.fileids()[:10])
print("Brown categories:", brown.categories())
file_id = brown.fileids()[0]
print("Sample file:", file_id)
print("First 30 words:", brown.words(file_id)[:30])
print("Raw text sample:", brown.raw(file_id)[:250])
print("Sentence sample:", brown.sents(file_id)[:2])
print("Inaugural files:", inaugural.fileids()[:5])
print("Reuters categories:", reuters.categories()[:10])
print("UDHR languages:", udhr.fileids()[:10])
