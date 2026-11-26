# Practical 5(b): Generate similar Hindi sentences
# Simple offline demonstration; the journal's iNLTK model requires legacy dependencies.
text = "मैं आज बहुत खुश हूं।"
variants = ["मैं आज बहुत प्रसन्न हूं।", "आज मैं खुश हूं।", "मैं आज आनंदित हूं।", "आज मेरा मन बहुत खुश है।"]
print("Original:", text)
print("Similar sentence examples:")
for sentence in variants: print(sentence)
print("For model-generated results, follow the iNLTK/Colab note in README.")
