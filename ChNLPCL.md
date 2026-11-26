# Natural Language Processing Practical Exam – Copy-Paste Cheat Sheet


**Cell 0 – run ONCE at the start (Google Colab / Jupyter, internet needed)**
```python
%pip install -q nltk spacy gensim textdistance scikit-learn pandas gTTS SpeechRecognition pydub
!python -m spacy download en_core_web_sm

import nltk
for pkg in ['punkt', 'punkt_tab', 'words', 'brown', 'inaugural', 'reuters', 'udhr', 'treebank', 'wordnet',
            'omw-1.4', 'stopwords', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng',
            'maxent_ne_chunker', 'maxent_ne_chunker_tab', 'state_union', 'universal_tagset']:
    nltk.download(pkg, quiet=True)
print("NLTK data ready")
```
(Newer NLTK needs `punkt_tab`, `averaged_perceptron_tagger_eng` and `maxent_ne_chunker_tab` – they are in the list above. This is the #1 reason for `LookupError` in the exam.)



python -m pip install --upgrade nltk spacy gensim textdistance scikit-learn pandas gTTS SpeechRecognition pydub
python -m nltk.downloader punkt punkt_tab brown inaugural reuters udhr treebank treebank_chunk wordnet omw-1.4 stopwords averaged_perceptron_tagger averaged_perceptron_tagger_eng maxent_ne_chunker maxent_ne_chunker_tab state_union universal_tagset
python -m spacy download en_core_web_sm


---

## Practical 1 – NLTK installation, text-to-speech, speech-to-text

### 1a Install NLTK (commands)
```
pip install --upgrade pip
pip install --user -U nltk
pip install --user -U numpy
python
>>> import nltk
```

### 1b Text to speech
```python
%pip install -q gTTS
from gtts import gTTS

mytext = "Welcome to Natural Language programming"
language = "en"
myobj = gTTS(text=mytext, lang=language, slow=False)
myobj.save("myfile.mp3")
print("myfile.mp3 created")

# play the file (works in Colab/Jupyter; falls back to playsound / Windows default player)
try:
    from IPython.display import Audio, display
    display(Audio("myfile.mp3", autoplay=True))
except Exception:
    try:
        from playsound import playsound
        playsound("myfile.mp3")
    except Exception:
        import os
        os.startfile("myfile.mp3")
```

### 1c Speech to text (needs a .wav file and internet)
```python
%pip install -q SpeechRecognition pydub
import os
import speech_recognition as sr

filename = "male.wav"
if not os.path.exists(filename):          # no wav file? make one from the mp3 of practical 1b (needs ffmpeg)
    try:
        from pydub import AudioSegment
        AudioSegment.from_mp3("myfile.mp3").export(filename, format="wav")
        print("male.wav created from myfile.mp3")
    except Exception as e:
        print("Put a wav file named male.wav in this folder first.", e)

r = sr.Recognizer()
with sr.AudioFile(filename) as source:
    audio_data = r.record(source)         # load the audio into memory
try:
    text = r.recognize_google(audio_data)  # Google Web Speech API (internet needed)
    print(text)
except sr.UnknownValueError:
    print("Speech was not understood")
except sr.RequestError as e:
    print("Could not reach the recognition service:", e)
```

---

## Practical 2 – Corpora, conditional frequency, tagging, word segmentation

### 2a Brown, Inaugural, Reuters, UDHR – fileids, raw, words, sents, categories
```python
import nltk
from nltk.corpus import brown, inaugural, reuters, udhr

print('File ids of brown corpus:\n', brown.fileids()[:10], '...')
ca01 = brown.words('ca01')
print('\nca01 has following words:\n', ca01)
print('\nca01 has', len(ca01), 'words')
print('\nraw text   :', brown.raw('ca01')[:100])
print('sentences  :', brown.sents('ca01')[:2])
print('\nCategories in brown corpus:\n', brown.categories())
print('news words :', brown.words(categories='news')[:8])

print('\nInaugural fileids:', inaugural.fileids()[:5])
print('Reuters categories:', reuters.categories()[:8])
print('UDHR languages    :', udhr.fileids()[:5], '| English words:', udhr.words('English-Latin1')[:8])

print('\nStatistics for each text:\n')
print('AvgWordLen\tAvgSentenceLen\tTimesEachWordAppears\tFileName')
for fileid in brown.fileids()[:10]:
    num_chars = len(brown.raw(fileid))
    num_words = len(brown.words(fileid))
    num_sents = len(brown.sents(fileid))
    num_vocab = len(set([w.lower() for w in brown.words(fileid)]))
    print(int(num_chars / num_words), '\t\t', int(num_words / num_sents), '\t\t', int(num_words / num_vocab), '\t\t', fileid)
```

### 2b Create and use your own corpora (plain text and categorised)
```python
import os
import nltk
from nltk.corpus import PlaintextCorpusReader, CategorizedPlaintextCorpusReader

corpus_root = 'my_corpus'
os.makedirs(corpus_root, exist_ok=True)
samples = {
    'sports_1.txt': 'Football is a popular game. The team won the match yesterday. Cricket is also loved by many fans.',
    'sports_2.txt': 'The tennis player served well. Fans cheered loudly in the stadium.',
    'tech_1.txt': 'Python is a programming language. NLTK is a library for natural language processing.',
    'tech_2.txt': 'Machine learning models learn from data. Deep learning needs a lot of computing power.'}
for name, content in samples.items():
    with open(os.path.join(corpus_root, name), 'w') as f:
        f.write(content)

# plain-text corpus
filelist = PlaintextCorpusReader(corpus_root, r'.*\.txt')
print('File list:', filelist.fileids())
print('Root     :', filelist.root)
print('\nAvgWordLen\tAvgSentenceLen\tTimesEachWordAppears\tFileName')
for fileid in filelist.fileids():
    num_chars = len(filelist.raw(fileid))
    num_words = len(filelist.words(fileid))
    num_sents = len(filelist.sents(fileid))
    num_vocab = len(set([w.lower() for w in filelist.words(fileid)]))
    print(int(num_chars / num_words), '\t\t', int(num_words / num_sents), '\t\t', int(num_words / num_vocab), '\t\t', fileid)

# categorised corpus: the category is taken from the file name (sports_1.txt -> sports)
cat_corpus = CategorizedPlaintextCorpusReader(corpus_root, r'.*\.txt', cat_pattern=r'(\w+)_\d+\.txt')
print('\nCategories    :', cat_corpus.categories())
print('Files (sports):', cat_corpus.fileids(categories='sports'))
print('Words (tech)  :', cat_corpus.words(categories='tech')[:10])
```

### 2c Conditional frequency distributions
```python
import nltk
from nltk.corpus import brown, inaugural, udhr

# (condition, word) pairs from Brown
genre_word = [(genre, word) for genre in ['news', 'romance'] for word in brown.words(categories=genre)]
print(len(genre_word))
print(genre_word[:4])
print(genre_word[-4:])

cfd = nltk.ConditionalFreqDist(genre_word)
print(cfd)
print(cfd.conditions())
print(cfd['news'])
print(cfd['romance'])
print(list(cfd['romance'])[:10])
print(cfd['romance'].most_common(5))

# modals by genre
genres = ['news', 'religion', 'hobbies', 'science_fiction', 'romance', 'humor']
modals = ['can', 'could', 'may', 'might', 'must', 'will']
cfd2 = nltk.ConditionalFreqDist((genre, word) for genre in genres
                                for word in brown.words(categories=genre))
cfd2.tabulate(conditions=genres, samples=modals)

# Inaugural: how often 'america' / 'citizen' are used per year
cfd3 = nltk.ConditionalFreqDist((target, fileid[:4]) for fileid in inaugural.fileids()
                                for w in inaugural.words(fileid)
                                for target in ['america', 'citizen'] if w.lower().startswith(target))
cfd3.tabulate(conditions=['america', 'citizen'], samples=['1789', '1861', '1933', '1961', '2009'])

# UDHR: cumulative word-length distribution per language
languages = ['Chickasaw', 'English', 'German_Deutsch', 'Greenlandic_Inuktikut', 'Hungarian_Magyar', 'Ibibio_Efik']
cfd4 = nltk.ConditionalFreqDist((lang, len(word)) for lang in languages for word in udhr.words(lang + '-Latin1'))
cfd4.tabulate(conditions=['English', 'German_Deutsch'], samples=range(10), cumulative=True)
```

### 2d Tagged corpora – tagged_words, tagged_sents
```python
import nltk
from nltk.corpus import brown, treebank

print(brown.tagged_words()[:8])
print(brown.tagged_sents()[0])
print(brown.tagged_words(tagset='universal')[:8])          # simplified universal tag set
print(brown.tagged_words(categories='news')[:5])
print(treebank.tagged_words()[:5])
print(treebank.tagged_sents()[0])

# most common tags in the news category
tag_fd = nltk.FreqDist(tag for (word, tag) in brown.tagged_words(categories='news', tagset='universal'))
print(tag_fd.most_common())

# bonus: sentence and word tokenization of your own text
from nltk import tokenize
para = "Hello! My name is mcc. Today you'll be learning NLTK."
sents = tokenize.sent_tokenize(para)
print("\nsentence tokenization:", sents)
for s in sents:
    print(tokenize.word_tokenize(s))
```

### 2e Most frequent noun tags
```python
import nltk
from collections import defaultdict
from nltk.corpus import brown

text = nltk.word_tokenize("Nick likes to play football. Nick does not like to play cricket.")
tagged = nltk.pos_tag(text)
print(tagged)

noun_words = [word for word, tag in tagged if tag in ('NN', 'NNS', 'NNP', 'NNPS')]
print(noun_words)

temp = defaultdict(int)
for w in noun_words:
    temp[w] += 1
print("Word with maximum frequency:", max(temp, key=temp.get))

# the same on a real tagged corpus: which noun TAGS and noun WORDS are most frequent
noun_tags = nltk.FreqDist(tag for (word, tag) in brown.tagged_words(categories='news') if tag.startswith('NN'))
print("\nMost frequent noun tags:", noun_tags.most_common(5))
noun_freq = nltk.FreqDist(word.lower() for (word, tag) in brown.tagged_words(categories='news') if tag.startswith('NN'))
print("Most frequent nouns    :", noun_freq.most_common(5))
```

### 2f Map words to properties using Python dictionaries
```python
# dictionary mapping a word to its properties
thisdict = {"brand": "Ford", "model": "Mustang", "year": 1964}
print(thisdict)
print(thisdict["brand"])
print(len(thisdict))
print(type(thisdict))

# word -> properties (part of speech, length, plural)
word_props = {
    'colorless': {'pos': 'JJ', 'length': 9},
    'ideas': {'pos': 'NNS', 'length': 5, 'singular': 'idea'},
    'sleep': {'pos': 'VB', 'length': 5},
    'furiously': {'pos': 'RB', 'length': 9}}
word_props['green'] = {'pos': 'JJ', 'length': 5}           # add a new entry
print(word_props['ideas']['pos'], '|', word_props['ideas'].get('singular'))
for word, props in word_props.items():
    print(f"{word:<10} -> {props}")

# word -> frequency
sentence = "the cat sat on the mat the end".split()
freq = {}
for w in sentence:
    freq[w] = freq.get(w, 0) + 1
print(freq)
```

### 2g DefaultTagger, RegexpTagger, UnigramTagger
```python
import nltk
from nltk.tag import DefaultTagger, RegexpTagger, UnigramTagger
from nltk.corpus import treebank, brown

def acc(tagger, sents):                        # .accuracy() in new NLTK, .evaluate() in old NLTK
    return tagger.accuracy(sents) if hasattr(tagger, 'accuracy') else tagger.evaluate(sents)

# i) DefaultTagger: tags EVERYTHING with the same tag
exptagger = DefaultTagger('NN')
testsentences = treebank.tagged_sents()[1000:]
print("DefaultTagger accuracy:", acc(exptagger, testsentences))
print(exptagger.tag_sents([['Hi', ','], ['How', 'are', 'you', '?']]))

# ii) Regular-expression tagger
test_sent = brown.sents(categories='news')[0]
regexp_tagger = RegexpTagger([
    (r'^-?[0-9]+(\.[0-9]+)?$', 'CD'),          # cardinal numbers
    (r'(The|the|A|a|An|an)$', 'AT'),           # articles
    (r'.*able$', 'JJ'),                        # adjectives
    (r'.*ness$', 'NN'),                        # nouns formed from adjectives
    (r'.*ly$', 'RB'),                          # adverbs
    (r'.*s$', 'NNS'),                          # plural nouns
    (r'.*ing$', 'VBG'),                        # gerunds
    (r'.*ed$', 'VBD'),                         # past tense verbs
    (r'.*', 'NN')])                            # default: noun
print(regexp_tagger)
print(regexp_tagger.tag(test_sent))

# iii) UnigramTagger: learns the most frequent tag of each word from training data
train_sents = treebank.tagged_sents()[:10]
tagger = UnigramTagger(train_sents)
print(treebank.sents()[0])
print('\n', tagger.tag(treebank.sents()[0]))                      # unseen words get None

tagger = UnigramTagger(model={'Pierre': 'NN'})                   # overriding the model by hand
print('\n', tagger.tag(treebank.sents()[0]))

# better: more training data + backoff to a default tagger
train, test = treebank.tagged_sents()[:3000], treebank.tagged_sents()[3000:]
uni = UnigramTagger(train, backoff=DefaultTagger('NN'))
print("\nUnigramTagger (3000 sentences + backoff) accuracy:", acc(uni, test))
```

### 2h Segment a hash-tag / URL without spaces using a word list, and score it
```python
import re, os

# word list file (created if missing)
word_list = ['check', 'domain', 'big', 'rocks', 'name', 'cheap', 'being', 'human', 'current', 'rates', 'ought',
             'to', 'go', 'down', 'apple', 'domains', 'honesty', 'hour', 'follow', 'back', 'social', 'media', '30',
             'seconds', 'earth', 'this', 'is', 'insane', 'it', 'time', 'what', 'my', 'let', 'us']
if not os.path.exists('words.txt'):
    with open('words.txt', 'w') as f:
        f.write('\n'.join(word_list))
with open('words.txt') as f:
    words = set(line.strip().lower() for line in f if line.strip())
print("Words in corpus file:", len(words))

def to_plain_text(text):
    """#whatismyname or www.whatismyname.com  ->  whatismyname"""
    if text.startswith('#'):
        return re.sub(r"[^\w']", '', text).lower()                      # hash tag: drop # and symbols
    parts = re.split(r'[./\s]+', text.lower())                           # URL: split on dots
    return ''.join(p for p in parts if p not in ('www', 'com', 'in', 'org', 'net', 'co', 'http:', 'https:'))

def segment(s):
    """dynamic programming: fewest unknown characters first, then fewest words"""
    n = len(s)
    best = [(0, 0, -1, '')] + [None] * n          # best[i] = (unknown chars, words, previous index, word)
    for i in range(1, n + 1):
        cands = []
        for j in range(max(0, i - 20), i):
            piece = s[j:i]
            u, w, _, _ = best[j]
            if piece in words:
                cands.append((u, w + 1, j, piece))
            elif i - j == 1:                       # unknown single character
                cands.append((u + 1, w, j, '?'))
        best[i] = min(cands)
    out, i = [], n
    while i > 0:
        _, _, j, piece = best[i]
        out.append(piece)
        i = j
    return out[::-1]

for text in ["#whatismyname", "www.whatismyname.com", "#letusgobigtime"]:
    plain = to_plain_text(text)
    found = [w for w in segment(plain) if w != '?']
    print("\nInput        :", text)
    print("Plain text   :", plain)
    for w in found:
        print("  ", w, "- appears in the corpus")
    print("Segmented    :", ' '.join(found))
    print("Score (words found):", len(found), "| characters covered:", sum(len(w) for w in found), "/", len(plain))
```

---

## Practical 3 – WordNet, stop words

### 3a Synsets, definitions, examples, antonyms
```python
import nltk
from nltk.corpus import wordnet

print(wordnet.synsets("computer"))
print(wordnet.synset("computer.n.01").definition())
print("Examples:", wordnet.synset("computer.n.01").examples())
print(wordnet.lemma('buy.v.01.buy').antonyms())
print(wordnet.lemma('good.a.01.good').antonyms())
```

### 3b Lemmas, hyponyms, hypernyms, similarity
```python
import nltk
from nltk.corpus import wordnet

print(wordnet.synsets("computer"))
print(wordnet.synset("computer.n.01").lemma_names())

for e in wordnet.synsets("computer"):                         # all lemmas for each synset
    print(f'{e} --> {e.lemma_names()}')

print(wordnet.synset('computer.n.01').lemmas())               # lemmas of a given synset
print(wordnet.lemma('computer.n.01.computing_device').synset())   # synset of a lemma
print(wordnet.lemma('computer.n.01.computing_device').name())     # name of a lemma

syn = wordnet.synset('computer.n.01')
print("Hypernyms:", syn.hypernyms())                          # more general concepts
print("Hyponyms :", syn.hyponyms()[:5], "...")                # more specific concepts
print([lemma.name() for synset in syn.hyponyms() for lemma in synset.lemmas()][:15])

vehicle = wordnet.synset('vehicle.n.01')
car = wordnet.synset('car.n.01')
print(car.lowest_common_hypernyms(vehicle))
print("Path similarity car/vehicle:", car.path_similarity(vehicle))
```

### 3c Synonyms and antonyms of "active"
```python
import nltk
from nltk.corpus import wordnet

print(wordnet.synsets("active"))
print(wordnet.lemma('active.a.01.active').antonyms())

synonyms, antonyms = set(), set()
for syn in wordnet.synsets("active"):
    for lemma in syn.lemmas():
        synonyms.add(lemma.name())
        for ant in lemma.antonyms():
            antonyms.add(ant.name())
print("Synonyms:", sorted(synonyms))
print("Antonyms:", sorted(antonyms))
```

### 3d Compare two nouns (word similarity)
```python
import nltk
from nltk.corpus import wordnet

syn1 = wordnet.synsets('football')
syn2 = wordnet.synsets('soccer')

# a word has several synsets, so compare every pair
for s1 in syn1:
    for s2 in syn2:
        print("Path similarity of:")
        print(s1, '(', s1.pos(), ')', '[', s1.definition(), ']')
        print(s2, '(', s2.pos(), ')', '[', s2.definition(), ']')
        print("   is", s1.path_similarity(s2))
        print()

print("Best match (Wu-Palmer):", max((s1.wup_similarity(s2) or 0, s1.name(), s2.name())
                                     for s1 in syn1 for s2 in syn2))
```

### 3e-i Stop words with NLTK (add / remove)
```python
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

text = "Yashesh likes to play football, however he is not too fond of tennis."
text_tokens = word_tokenize(text)

print([w for w in text_tokens if w not in stopwords.words('english')])

all_stopwords = stopwords.words('english')
all_stopwords.append('play')                                   # add the word "play"
print([w for w in text_tokens if w not in all_stopwords])

all_stopwords.remove('not')                                    # remove "not"
print([w for w in text_tokens if w not in all_stopwords])
```

### 3e-ii Stop words with Gensim (add / remove)
```python
from gensim.parsing.preprocessing import remove_stopwords, STOPWORDS
from nltk.tokenize import word_tokenize

text = "Yashesh likes to play football, however he is not too fond of tennis."
print(remove_stopwords(text))
print(sorted(STOPWORDS)[:15], '...')

text_tokens = word_tokenize(text)
all_stopwords_gensim = STOPWORDS.union(set(['likes', 'play']))          # add words
print([w for w in text_tokens if w not in all_stopwords_gensim])

all_stopwords_gensim = STOPWORDS.difference({"not"})                    # remove a word
print([w for w in text_tokens if w not in all_stopwords_gensim])
```

### 3e-iii Stop words with spaCy (add / remove)
```python
from spacy.lang.en.stop_words import STOP_WORDS
from nltk.tokenize import word_tokenize

text = "Yashesh likes to play football, however he is not too fond of tennis."
text_tokens = word_tokenize(text)

all_stopwords = set(STOP_WORDS)
all_stopwords.add("play")                                      # add
print([w for w in text_tokens if w not in all_stopwords])

all_stopwords.remove('not')                                    # remove
print([w for w in text_tokens if w not in all_stopwords])
```

---

## Practical 4 – Text tokenization

### 4a Python `split()`
```python
text = """ This tool is an a beta stage. Alexa developers can use Get Metrics API to seamlessly analyse metric. It also supports custom skill model, prebuilt Flash Briefing model, and the Smart Home Skill API. You can use this tool for creation of monitors, alarms, and dashboards that spotlight changes. The release of these three tools will enable developers to create visual rich skills for Alexa devices with screens. Amazon describes these tools as the collection of tech and tools for creating visually rich and interactive voice experiences. """

data = text.split('.')                 # sentence-like pieces
for i in data:
    print(i)

print(text.split()[:12])               # word tokens (split on whitespace)
```

### 4b Regular expressions
```python
import re
from nltk.tokenize import RegexpTokenizer

tk = RegexpTokenizer(r'\s+', gaps=True)          # gaps=True: the pattern describes the SEPARATORS
sentence = "I love to study Natural Language Processing in Python"
print(tk.tokenize(sentence))

print(RegexpTokenizer(r'\w+').tokenize("Hello, world! It's 5 o'clock."))   # pattern describes the TOKENS
print(re.findall(r"\w+", sentence))                                       # plain re module
```

### 4c NLTK
```python
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize

sentence = "I love to study Natural Language Processing in Python"
print(word_tokenize(sentence))
print(sent_tokenize("Hello! My name is mcc. Today you'll be learning NLTK."))
```

### 4d spaCy
```python
import spacy

nlp = spacy.blank("en")                      # blank English pipeline = tokenizer only (no model download)
sentence = "I love to study Natural Language Processing in Python"
doc = nlp(sentence)                          # Doc = container for a sequence of Token objects
words = [word.text for word in doc]
print(words)
```

### 4e Keras
```python
sentence = "I love to study Natural Language Processing in Python"
try:
    from keras.preprocessing.text import text_to_word_sequence            # Keras 2 / old TensorFlow
except Exception:
    try:
        from tensorflow.keras.preprocessing.text import text_to_word_sequence
    except Exception:                                                     # Keras 3: function removed -> same behaviour
        import re
        def text_to_word_sequence(text, filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n', lower=True, split=" "):
            if lower:
                text = text.lower()
            text = re.sub('[' + re.escape(filters) + ']', split, text)
            return [w for w in text.split(split) if w]

print(text_to_word_sequence(sentence))
```

### 4f Gensim
```python
from gensim.utils import tokenize

sentence = "I love to study Natural Language Processing in Python"
print(list(tokenize(sentence)))
print(list(tokenize(sentence, lowercase=True)))
```

---

## Practical 5 – NLP for Indian languages

### 5 Hindi tokenization, similar sentences, language identification (pure Python – runs anywhere)
```python
import re
import itertools

# a) word tokenization of Hindi text
# \u0964 (danda) and \u0965 are punctuation, so they are excluded from the word range
hindi_text = "प्राकृतिक भाषा सीखना बहुत दिलचस्प है।"
tokens = re.findall(r'[\u0900-\u0963\u0966-\u097F]+|[A-Za-z0-9]+|[^\s\w]', hindi_text)
print(tokens)

# b) similar sentences: replace words by synonyms and combine the alternatives
synonyms = {'आज': ['अभी', 'आजकल'],
            'बहुत': ['अत्यधिक', 'काफ़ी', 'बेहद'],
            'खुश': ['प्रसन्न', 'ख़ुश']}

def similar_sentences(sentence, n=5):
    words = sentence.split()
    options = [[w] + synonyms.get(w, []) for w in words]
    combos = (' '.join(c) for c in itertools.product(*options))
    return [c for c in itertools.islice(combos, n + 1) if c != sentence][:n]

for s in similar_sentences('मैं आज बहुत खुश हूं', 5):
    print(s)

# c) identify the language from the Unicode block of the characters
ranges = {'Hindi/Marathi/Sanskrit (Devanagari)': (0x0900, 0x097F), 'Bengali': (0x0980, 0x09FF),
          'Punjabi (Gurmukhi)': (0x0A00, 0x0A7F), 'Gujarati': (0x0A80, 0x0AFF), 'Odia': (0x0B00, 0x0B7F),
          'Tamil': (0x0B80, 0x0BFF), 'Telugu': (0x0C00, 0x0C7F), 'Kannada': (0x0C80, 0x0CFF),
          'Malayalam': (0x0D00, 0x0D7F), 'English (Latin)': (0x0041, 0x007A)}

def identify_language(text):
    votes = {}
    for ch in text:
        for lang, (lo, hi) in ranges.items():
            if lo <= ord(ch) <= hi:
                votes[lang] = votes.get(lang, 0) + 1
    return max(votes, key=votes.get) if votes else 'unknown'

for t in ['બીના કાપડિયા', 'मैं आज बहुत खुश हूं', 'நான் மகிழ்ச்சியாக இருக்கிறேன்', 'আমি খুব খুশি', 'I am happy']:
    print(f"{t:<32} -> {identify_language(t)}")
```

### 5 (journal version) with the `inltk` library – only works on an old Colab (torch 1.3.1)
```python
!pip install torch==1.3.1+cpu -f https://download.pytorch.org/whl/torch_stable.html
!pip install inltk
!pip install tornado==4.5.3

from inltk.inltk import setup
setup('hi')

from inltk.inltk import tokenize, get_similar_sentences
hindi_text = """प्राकृतिक भाषा सीखना बहुत दिलचस्प है।"""
print(tokenize(hindi_text, "hi"))                                   # a) tokenization
print(get_similar_sentences('मैं आज बहुत खुश हूं', 5, 'hi'))          # b) similar sentences

setup('gu')
from inltk.inltk import identify_language
print(identify_language('બીના કાપડિયા'))                              # c) language identification -> gujarati
```

---

## Practical 6 – POS tagging, chunking, NER

### 6a Sentence/word tokenization, POS tagging, chunking of user text (NLTK)
```python
import nltk
from nltk import tokenize, tag, chunk

para = "Hello! My name is mcc. Today you'll be learning NLTK."
sents = tokenize.sent_tokenize(para)
print("\nsentence tokenization\n===================\n", sents)

print("\nword tokenization\n===================")
words_per_sentence = []
for s in sents:
    words = tokenize.word_tokenize(s)
    words_per_sentence.append(words)
    print(words)

tagged_words = [tag.pos_tag(words) for words in words_per_sentence]       # POS tagging (each sentence its own tags)
print("\nPOS Tagging\n===========")
for t in tagged_words:
    print(t)

print("\nNamed-entity chunking\n========")
for t in tagged_words:
    print(chunk.ne_chunk(t))

# noun-phrase chunking with a regular-expression grammar
grammar = "NP: {<DT>?<JJ>*<NN.*>+}"
cp = chunk.RegexpParser(grammar)
sentence = tag.pos_tag(tokenize.word_tokenize("The little yellow dog barked at the cat"))
tree = cp.parse(sentence)
print("\nNP chunking\n", tree)
for st in tree.subtrees(filter=lambda x: x.label() == 'NP'):
    print("NP:", ' '.join(w for w, t in st.leaves()))
```

### 6b Named entity recognition with spaCy
```python
import spacy

nlp = spacy.load("en_core_web_sm")
text = ("When Sebastian Thrun started working on self-driving cars at "
        "Google in 2007, few people outside of the company took him "
        "seriously. “I can tell you very senior CEOs of major American "
        "car companies would shake my hand and turn away because I wasn’t "
        "worth talking to,” said Thrun, in an interview with Recode earlier "
        "this week.")
doc = nlp(text)

print("Noun phrases:", [chunk.text for chunk in doc.noun_chunks])
print("Verbs:", [token.lemma_ for token in doc if token.pos_ == "VERB"])
print("\nNamed entities:")
for ent in doc.ents:
    print(f"  {ent.text:<22} {ent.label_:<10} {spacy.explain(ent.label_)}")
```

### 6c NER / chunk tree from the treebank corpus
```python
import nltk
from nltk.corpus import treebank_chunk

print(treebank_chunk.tagged_sents()[0])
tree = treebank_chunk.chunked_sents()[0]
print(tree)
tree.pretty_print()                      # text drawing of the tree (works in Colab)
try:
    tree.draw()                          # window drawing (works in IDLE / desktop Python only)
except Exception as e:
    print("draw() needs a desktop window:", e)
```

---

## Practical 7 – Finite state automata, CFG, chart parsing

### 7a Define a grammar with NLTK and parse a sentence
```python
import nltk
from nltk import tokenize

grammar1 = nltk.CFG.fromstring("""
S -> VP
VP -> VP NP
NP -> Det NP
Det -> 'that'
NP -> 'flight'
VP -> 'Book'
""")

sentence = "Book that flight"
all_tokens = tokenize.word_tokenize(sentence)
print(all_tokens)

parser = nltk.ChartParser(grammar1)
for tree in parser.parse(all_tokens):
    print(tree)
    tree.pretty_print()
    try:
        tree.draw()                      # only on desktop Python (IDLE)
    except Exception:
        pass
```

### 7b Finite automaton for the regular expression 101+
```python
# DFA as a transition table: q0 -1-> q1 -0-> q2 -1-> q3(accepting) -1-> q3
def run_dfa(s, delta, start, accepting):
    state = start
    for ch in s:
        state = delta.get((state, ch))
        if state is None:                       # no transition = dead state
            return "Rejected"
    return "Accepted" if state in accepting else "Rejected"

delta_101 = {('q0', '1'): 'q1', ('q1', '0'): 'q2', ('q2', '1'): 'q3', ('q3', '1'): 'q3'}

inputs = ['1', '10101', '101', '10111', '01010', '100', '', '10111101', '1011111']
for s in inputs:
    print(f"{s!r:<12} -> {run_dfa(s, delta_101, 'q0', {'q3'})}")
```

### 7c Finite automaton for (a+b)*bba  (strings over {a,b} that END with bba)
```python
def run_dfa(s, delta, start, accepting):
    state = start
    for ch in s:
        state = delta.get((state, ch))
        if state is None:
            return "Rejected"
    return "Accepted" if state in accepting else "Rejected"

# q0: no progress, q1: ends with b, q2: ends with bb, q3: ends with bba (accepting)
delta_bba = {('q0', 'a'): 'q0', ('q0', 'b'): 'q1',
             ('q1', 'a'): 'q0', ('q1', 'b'): 'q2',
             ('q2', 'a'): 'q3', ('q2', 'b'): 'q2',
             ('q3', 'a'): 'q0', ('q3', 'b'): 'q1'}

inputs = ['bba', 'ababbba', 'abba', 'abb', 'baba', 'bbb', '', 'abc']
for s in inputs:
    print(f"{s!r:<10} -> {run_dfa(s, delta_bba, 'q0', {'q3'})}")
```

### 7d Deductive chart parsing with a context-free grammar
```python
import nltk
from nltk import tokenize

grammar1 = nltk.CFG.fromstring("""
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
all_tokens = tokenize.word_tokenize(sentence)
print(all_tokens)

parser = nltk.ChartParser(grammar1)
trees = list(parser.parse(all_tokens))
print("Number of parses (the sentence is ambiguous):", len(trees))
for tree in trees:
    print(tree)
    tree.pretty_print()
    try:
        tree.draw()
    except Exception:
        pass
```

---

## Practical 8 – Stemming and lemmatization

```python
import nltk
from nltk.stem import PorterStemmer, LancasterStemmer, RegexpStemmer, SnowballStemmer, WordNetLemmatizer

porter = PorterStemmer()
lancaster = LancasterStemmer()
regexp = RegexpStemmer('ing$|s$|e$|able$', min=4)
snowball = SnowballStemmer('english')

print('PorterStemmer     :', porter.stem('writing'))
print('LancasterStemmer  :', lancaster.stem('writing'))
print('RegexpStemmer     :', regexp.stem('writing'))
print('SnowballStemmer   :', snowball.stem('writing'))

words = ['writing', 'studies', 'running', 'happily', 'generously', 'organization']
print(f"\n{'word':<14}{'Porter':<12}{'Lancaster':<12}{'Regexp':<12}{'Snowball':<12}")
for w in words:
    print(f"{w:<14}{porter.stem(w):<12}{lancaster.stem(w):<12}{regexp.stem(w):<12}{snowball.stem(w):<12}")

# lemmatization (needs wordnet) - gives real dictionary words
lemmatizer = WordNetLemmatizer()
print("\nword :\tlemma")
print("rocks :", lemmatizer.lemmatize("rocks"))
print("corpora :", lemmatizer.lemmatize("corpora"))
print("better :", lemmatizer.lemmatize("better", pos="a"))     # a = adjective
print("running (verb):", lemmatizer.lemmatize("running", pos="v"))
print("running (noun):", lemmatizer.lemmatize("running", pos="n"))
```

---

## Practical 9 – Naive Bayes text classifier (spam / ham)

```python
import os, re
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# spam.csv (columns v1 = label, v2 = message) - a small sample is created if the file is missing
if not os.path.exists('spam.csv'):
    rng = np.random.default_rng(0)
    ham = ["Ok lar... Joking wif u oni", "I will call you later", "Are we meeting for lunch today?",
           "Can you send me the notes from class", "See you at the station at 6", "Thanks for your help yesterday"]
    spam = ["WINNER!! You have won a free prize. Call now to claim", "Free entry in a weekly competition. Text WIN to 80086",
            "URGENT! Your mobile number has won 1000 cash. Claim now", "Congratulations! Free ringtone, reply YES to claim"]
    rows = [('ham', rng.choice(ham) + ' ' + str(i)) for i in range(70)] + \
           [('spam', rng.choice(spam) + ' ' + str(i)) for i in range(30)]
    pd.DataFrame(rows, columns=['v1', 'v2']).to_csv('spam.csv', index=False, encoding='latin-1')
    print("spam.csv not found - sample file created")

sms_data = pd.read_csv("spam.csv", encoding='latin-1')[['v1', 'v2']]
print(sms_data['v1'].value_counts())

# pre-processing: keep letters, lower-case, remove stop words, stem
stemming = PorterStemmer()
stop_words = set(stopwords.words('english'))
corpus = []
for text in sms_data['v2']:
    words = re.sub('[^a-zA-Z]', ' ', str(text)).lower().split()
    words = [stemming.stem(w) for w in words if w not in stop_words]
    corpus.append(' '.join(words))

# bag of words
countvectorizer = CountVectorizer()
x = countvectorizer.fit_transform(corpus).toarray()
y = sms_data['v1'].values
print("Feature matrix:", x.shape)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, stratify=y, random_state=2)

multinomialnb = MultinomialNB()
multinomialnb.fit(x_train, y_train)
y_pred = multinomialnb.predict(x_test)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))
print("accuracy_score: ", accuracy_score(y_test, y_pred))

# classify a new message
def classify(msg):
    words = re.sub('[^a-zA-Z]', ' ', msg).lower().split()
    clean = ' '.join(stemming.stem(w) for w in words if w not in stop_words)
    return multinomialnb.predict(countvectorizer.transform([clean]))[0]

print(classify("Congratulations you have won a free prize, claim now"))
print(classify("Are we meeting for lunch tomorrow"))
```

---

## Practical 10 – POS tagging, statistical / probabilistic / Malt parsing

### 10a-i POS tagging with spaCy
```python
import spacy
from spacy.attrs import POS

sp = spacy.load('en_core_web_sm')
sen = sp(u"I like to play football. I hated it in my childhood though")
print(sen.text)
print(sen[7].pos_)
print(sen[7].tag_)
print(spacy.explain(sen[7].tag_))

for word in sen:
    print(f'{word.text:{12}} {word.pos_:{10}} {word.tag_:{8}} {spacy.explain(word.tag_)}')

# the same word, different tag depending on context
for text, index in [(u'Can you google it?', 2), (u'Can you search it on google?', 5)]:
    sen2 = sp(text)
    word = sen2[index]
    print(f'{word.text:{12}} {word.pos_:{10}} {word.tag_:{8}} {spacy.explain(word.tag_)}')

# number of each POS tag
num_pos = sen.count_by(POS)
for k, v in sorted(num_pos.items()):
    print(f'{k}. {sen.vocab[k].text:{8}}: {v}')

# dependency tree: inside Colab/Jupyter use render; in IDLE use displacy.serve (open http://127.0.0.1:5000)
from spacy import displacy
displacy.render(sen, style='dep', jupyter=True, options={'distance': 120})
# displacy.serve(sen, style='dep', options={'distance': 120})
```

### 10a-ii POS tagging with NLTK (state_union corpus, custom sentence tokenizer)
```python
import nltk
from nltk.corpus import state_union
from nltk.tokenize import PunktSentenceTokenizer

train_text = state_union.raw("2005-GWBush.txt")
sample_text = state_union.raw("2006-GWBush.txt")

custom_sent_tokenizer = PunktSentenceTokenizer(train_text)        # train the Punkt tokenizer
tokenized = custom_sent_tokenizer.tokenize(sample_text)

def process_content():
    try:
        for i in tokenized[:2]:
            words = nltk.word_tokenize(i)
            tagged = nltk.pos_tag(words)
            print(tagged)
    except Exception as e:
        print(str(e))

process_content()
```

### 10b-i Statistical parsing – usage of "give" and "gave" in the Penn Treebank sample
```python
import nltk
from nltk.corpus import treebank

def give(t):
    return t.label() == 'VP' and len(t) > 2 and t[1].label() == 'NP' \
        and (t[2].label() == 'PP-DTV' or t[2].label() == 'NP') \
        and ('give' in t[0].leaves() or 'gave' in t[0].leaves())

def sent(t):
    return ' '.join(token for token in t.leaves() if token[0] not in '*-0')

def print_node(t, width):
    output = "%s %s: %s / %s: %s" % (sent(t[0]), t[1].label(), sent(t[1]), t[2].label(), sent(t[2]))
    if len(output) > width:
        output = output[:width] + "..."
    print(output)

for tree in treebank.parsed_sents():
    for t in tree.subtrees(give):
        print_node(t, 72)
```

### 10b-ii Probabilistic parsing (PCFG + Viterbi parser)
```python
import nltk
from nltk import PCFG

grammar = PCFG.fromstring('''
NP -> NNS [0.5] | JJ NNS [0.3] | NP CC NP [0.2]
NNS -> "men" [0.1] | "women" [0.2] | "children" [0.3] | NNS CC NNS [0.4]
JJ -> "old" [0.4] | "young" [0.6]
CC -> "and" [0.9] | "or" [0.1]
''')
print(grammar)

viterbi_parser = nltk.ViterbiParser(grammar)       # returns the single most probable parse
token = "old men and women".split()
print("Output: ")
for x in viterbi_parser.parse(token):
    print(x)                                       # (p=...) is the probability of the tree
```

### 10c Malt parsing (needs Java + MaltParser files)
```python
# Requirements: 1) Java installed   2) maltparser-1.7.2 folder unzipped in the working folder
# 3) engmalt.linear-1.7.mco in the working folder
# 4) environment variables: MALT_PARSER -> maltparser-1.7.2 folder, MALT_MODEL -> engmalt.linear-1.7.mco
from nltk.parse import malt

mp = malt.MaltParser('maltparser-1.7.2', 'engmalt.linear-1.7.mco')
t = mp.parse_one('I saw a bird from my window.'.split()).tree()
print(t)
t.draw()
```

If MaltParser is not available, show a dependency parse with spaCy instead (same idea: head–dependent relations):
```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("I saw a bird from my window.")
print(f"{'token':<8}{'dependency':<12}{'head':<8}")
for token in doc:
    print(f"{token.text:<8}{token.dep_:<12}{token.head.text:<8}")

def to_tree(token):                              # bracketed tree like the journal output
    kids = [to_tree(c) for c in token.children]
    return f"({token.text} {' '.join(kids)})" if kids else token.text
print(to_tree(next(doc.sents).root))
```

---

## Practical 11 – Multiword expressions, normalized web distance, word sense disambiguation

### 11a Multiword expressions
```python
from nltk.tokenize import MWETokenizer, sent_tokenize, word_tokenize

s = r'''Good cake cost Rs.1500\kg in Mumbai. Please buy me one of them. I love New York and Hong Kong.

Thanks.'''
mwe = MWETokenizer([('New', 'York'), ('Hong', 'Kong'), ('Good', 'cake')], separator='_')
for sent in sent_tokenize(s):
    print(mwe.tokenize(word_tokenize(sent)))
```

### 11b Normalized web distance and word similarity (clustering similar names)
```python
import re
import math
import numpy as np
from sklearn.cluster import AgglomerativeClustering

try:
    import textdistance                                   # pip install textdistance
    jaro_winkler = textdistance.jaro_winkler
except ImportError:                                       # same function written by hand
    def jaro(s1, s2):
        if s1 == s2:
            return 1.0
        l1, l2 = len(s1), len(s2)
        if l1 == 0 or l2 == 0:
            return 0.0
        dist = max(l1, l2) // 2 - 1
        m1, m2, matches = [False] * l1, [False] * l2, 0
        for i in range(l1):
            for j in range(max(0, i - dist), min(i + dist + 1, l2)):
                if not m2[j] and s1[i] == s2[j]:
                    m1[i] = m2[j] = True
                    matches += 1
                    break
        if matches == 0:
            return 0.0
        k = mism = 0
        for i in range(l1):
            if m1[i]:
                while not m2[k]:
                    k += 1
                if s1[i] != s2[k]:
                    mism += 1
                k += 1
        return (matches / l1 + matches / l2 + (matches - mism / 2) / matches) / 3

    def jaro_winkler(s1, s2, p=0.1):
        j, prefix = jaro(s1, s2), 0
        for a, b in zip(s1[:4], s2[:4]):
            if a != b:
                break
            prefix += 1
        return j + prefix * p * (1 - j)

texts = ['Reliance supermarket', 'Reliance hypermarket', 'Reliance', 'Reliance', 'Reliance downtown', 'Relianc market',
         'Mumbai', 'Mumbai Hyper', 'Mumbai dxb', 'mumbai airport',
         'k.m trading', 'KM Trading', 'KM trade', 'K.M. Trading', 'KM.Trading']

def normalize(text):
    """Keep only lower-cased letters and numbers"""
    return re.sub('[^a-z0-9]+', ' ', text.lower())

def group_texts(texts, threshold=0.4):
    """Replace each text with the representative of its cluster"""
    normalized_texts = np.array([normalize(text) for text in texts])
    distances = 1 - np.array([[jaro_winkler(one, another) for one in normalized_texts] for another in normalized_texts])
    try:
        clustering = AgglomerativeClustering(distance_threshold=threshold, metric="precomputed",
                                             linkage="complete", n_clusters=None).fit(distances)
    except TypeError:                                     # scikit-learn older than 1.2 used 'affinity'
        clustering = AgglomerativeClustering(distance_threshold=threshold, affinity="precomputed",
                                             linkage="complete", n_clusters=None).fit(distances)
    centers = dict()
    for cluster_id in set(clustering.labels_):
        index = clustering.labels_ == cluster_id
        centrality = distances[:, index][index].sum(axis=1)
        centers[cluster_id] = str(normalized_texts[index][centrality.argmin()])
    return [centers[i] for i in clustering.labels_]

print(group_texts(texts))

# Normalized Web Distance formula  NWD(x,y) = (max(log f(x), log f(y)) - log f(x,y)) / (log N - min(log f(x), log f(y)))
# f = number of web pages containing the term(s), N = total pages indexed.  (counts below are made-up examples)
def nwd(fx, fy, fxy, N):
    lx, ly, lxy = math.log(fx), math.log(fy), math.log(fxy)
    return (max(lx, ly) - lxy) / (math.log(N) - min(lx, ly))

N = 10 ** 10
print("NWD(horse, rider)    :", round(nwd(46_700_000, 12_200_000, 2_630_000, N), 3))   # related words -> small
print("NWD(horse, invoice)  :", round(nwd(46_700_000, 20_500_000, 150_000, N), 3))     # unrelated -> larger
```

### 11c Word sense disambiguation
```python
import nltk
from nltk.corpus import wordnet as wn
from nltk.wsd import lesk

def get_first_sense(word, pos=None):
    synsets = wn.synsets(word, pos) if pos else wn.synsets(word)
    return synsets[0]                                    # first sense = most frequent sense

best_synset = get_first_sense('bank')
print('%s: %s' % (best_synset.name(), best_synset.definition()))
best_synset = get_first_sense('set', 'n')
print('%s: %s' % (best_synset.name(), best_synset.definition()))
best_synset = get_first_sense('set', 'v')
print('%s: %s' % (best_synset.name(), best_synset.definition()))

# Lesk algorithm: picks the sense whose definition overlaps most with the context words
for sentence in ["I went to the bank to deposit my money", "The river bank was covered with grass"]:
    sense = lesk(sentence.split(), 'bank', 'n')
    print(f"\n{sentence}\n -> {sense.name()}: {sense.definition()}")
```
