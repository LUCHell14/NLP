# Practical 4(a): Tokenization using Python split()
text = "This tool supports custom skill models. It creates monitors, alarms, and dashboards."
print("Sentence tokens:")
for sentence in text.split("."):
    if sentence.strip(): print(sentence.strip())
print("Word tokens:", text.split())
