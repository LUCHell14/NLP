# Practical 2(b): Create and use your own plaintext corpus
# Make a folder named my_corpus beside this program and add .txt files to it.
from pathlib import Path
import nltk
from nltk.corpus import PlaintextCorpusReader
root = Path(__file__).parent / "my_corpus"
root.mkdir(exist_ok=True)
example = root / "sample.txt"
if not example.exists():
    example.write_text("Natural language processing is interesting. Python makes NLP easier.", encoding="utf-8")
corpus = PlaintextCorpusReader(str(root), r".*\.txt")
print("Files:", corpus.fileids())
for name in corpus.fileids():
    words = corpus.words(name)
    sentences = corpus.sents(name)
    print("\nFile:", name)
    print("Words:", words)
    print("Total words:", len(words))
    print("Sentences:", len(sentences))
