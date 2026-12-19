from pipeline import ask

r = ask("what happens to my time off if I quit?", "employee", use_rewrite=True)
print(r["queries"], [c["source"] for c in r["contexts"]])
r = ask("what happens to my time off if i quit?", "employee")
print(r["queries"])