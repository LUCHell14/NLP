NLP PRACTICALS 1 TO 9 — PYTHON IDLE WINDOWS PACKAGE
==================================================

This ZIP contains separate .py files for each sub-practical found in the uploaded NLP Lab Manual. Practical 10 and 11 are intentionally excluded.

SETUP
1. Install Python 3.11 (64-bit) from https://www.python.org/downloads/.
2. During setup, tick “Add Python to PATH”. Ensure pip and IDLE are selected.
3. Open Windows Command Prompt (CMD), not the IDLE Shell.
4. Run these commands:

   py -m pip install --upgrade pip
   py -m pip install nltk numpy pandas scikit-learn gTTS playsound==1.2.2 SpeechRecognition spacy gensim tensorflow

5. Download the spaCy English model:

   py -m spacy download en_core_web_sm

6. NLTK datasets are downloaded automatically by most scripts when they run. Internet is needed for first-time downloads.

RUN IN IDLE
1. Extract this ZIP.
2. Right-click a .py file and choose Edit with IDLE (or open IDLE > File > Open).
3. Press F5 to run. Read output in the Python Shell.

IMPORTANT NOTES
- Practical 1(a): NLTK installation is a setup task; follow the setup steps above.
- Practical 1(b) text-to-speech uses Google TTS and internet; it creates myfile.mp3.
- Practical 1(c) speech-to-text needs a WAV file named male.wav in the same folder and internet for Google recognition.
- Practical 2(b) creates a my_corpus folder and sample.txt automatically. You can add your own .txt files there.
- Practical 2(h) uses a small built-in word list so no external words.txt file is needed.
- Practical 3(e) contains NLTK, Gensim and spaCy stopword examples. If a library/model is unavailable, that section prints a message and continues.
- Practical 5: the journal's iNLTK examples are designed for Google Colab and depend on old package versions. To keep the work runnable in current local Python IDLE, the included Hindi tokenization, similar-sentence and language-identification files are lightweight offline demonstrations, not exact iNLTK model outputs.
- Practical 6(c) and Practical 7(a)/(d) open a tree diagram window; close it to continue.
- Practical 9 uses a small built-in SMS sample dataset instead of requiring a separate spam.csv download. It demonstrates the same preprocessing, CountVectorizer, train/test split and Multinomial Naive Bayes workflow.
- TensorFlow and Gensim can be large or may have Python-version/platform compatibility limits. If installation fails, send the exact CMD error or a screenshot.

FILES
Practical 1: 2 programs (plus NLTK installation in this README)
Practical 2: 8 programs
Practical 3: 5 programs
Practical 4: 6 programs
Practical 5: 3 programs
Practical 6: 3 programs
Practical 7: 4 programs
Practical 8: 5 programs
Practical 9: 1 program
TOTAL: 37 separate Python programs

These are adapted study versions based on the journal topics, with local paths/dependencies adjusted for Python IDLE. Compare with your journal's wording before writing your final practical record.
