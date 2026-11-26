# Practical 2(h): Segment hashtag or URL using a small word corpus
import re
WORDS = set("what is my name check back domain social big media rocks seconds earth this human current insane time apple let us go down follow".split())
def segment(text):
    text = re.sub(r"^www\.|\.com$|^#", "", text.lower())
    result = []
    while text:
        matches = [w for w in WORDS if text.startswith(w)]
        if not matches:
            result.append("[" + text[0] + "]")
            text = text[1:]
        else:
            word = max(matches, key=len)
            result.append(word)
            text = text[len(word):]
    return result
choice = input("1. Hashtag  2. URL : ").strip()
value = "#whatismyname" if choice == "1" else "www.whatismyname.com"
print("Input:", value)
parts = segment(value)
print("Segmented words:", " ".join(parts))
print("Score (matched words):", sum(not x.startswith("[") for x in parts))
