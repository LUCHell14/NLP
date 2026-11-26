# Practical 5(a): Hindi word tokenization (offline-friendly alternative)
# The journal uses iNLTK/Colab. This local IDLE version uses Indic punctuation/space splitting.
import re
hindi_text = "प्राकृतिक भाषा सीखना बहुत दिलचस्प है।"
tokens = [x for x in re.split(r"[\s।,!?]+", hindi_text) if x]
print("Hindi text:", hindi_text)
print("Tokens:", tokens)
print("Note: For the exact iNLTK subword output, use the iNLTK setup described in README.")
