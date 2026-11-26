# Practical 4(b): Tokenization using regular expressions
import re
text = "I love to study Natural Language Processing in Python. Email: test@example.com"
print("Whitespace tokens:", re.split(r"\s+", text.strip()))
print("Word tokens:", re.findall(r"[A-Za-z]+", text))
