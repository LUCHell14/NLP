# Practical 5(c): Identify an Indian language using Unicode character ranges
# Lightweight local demonstration for Hindi, Gujarati, Bengali, Tamil and Telugu.
def identify_language(text):
    for ch in text:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F: return "Hindi / Devanagari"
        if 0x0A80 <= code <= 0x0AFF: return "Gujarati"
        if 0x0980 <= code <= 0x09FF: return "Bengali"
        if 0x0B80 <= code <= 0x0BFF: return "Tamil"
        if 0x0C00 <= code <= 0x0C7F: return "Telugu"
    return "Language not identified by this demo"
text = input("Enter text: ")
print("Identified language:", identify_language(text))
