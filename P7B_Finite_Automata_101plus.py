# Practical 7(b): Finite automaton for regular expression 101+
def FA(s):
    if len(s) < 3 or not s.startswith("101"): return "Rejected"
    return "Accepted" if all(ch == "1" for ch in s[3:]) else "Rejected"
inputs = ["1", "10101", "101", "10111", "01010", "100", "", "10111101"]
for value in inputs: print(value, "->", FA(value))
