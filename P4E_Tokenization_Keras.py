# Practical 4(e): Tokenization using Keras
# Install: py -m pip install tensorflow
from tensorflow.keras.preprocessing.text import text_to_word_sequence
text = "I love to study Natural Language Processing in Python."
print(text_to_word_sequence(text))
