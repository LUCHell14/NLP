# Practical 7(c): Finite automaton for (a+b)*bba
def FA(s):
    if any(ch not in "ab" for ch in s): return "Rejected"
    return "Accepted" if s.endswith("bba") else "Rejected"
inputs = ["bba", "ababbba", "abba", "abb", "baba", "bbb", ""]
for value in inputs: print(value, "->", FA(value))
