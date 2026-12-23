import json
L = json.load(open("labels.json"))
for q in json.load(open("queries_stage3.json")):
    if L.get(q["id"]) in ("present", "absent"):
        continue
    ans = ""
    while ans not in ("p", "a"):
        ans = input(f'\n{q["id"]}: {q["text"]}\npresent (p) or absent (a)? ').strip().lower()
    L[q["id"]] = "present" if ans == "p" else "absent"
    json.dump(L, open("labels.json", "w"), indent=1)
print("\nLabelled", len(L), "of 20")
