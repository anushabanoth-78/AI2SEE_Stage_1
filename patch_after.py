from pathlib import Path

FUNCTION = '''def rank(model, processor, index, vectors, text):
    """Return (score, frame position). Handles 'X after Y is/are gone'."""
    match = re.match(r"(.+?)\\bafter\\b(.+?)\\b(?:is|are|has|have) (?:gone|left)\\W*$",
                     text, re.IGNORECASE)
    if not match:
        scores = vectors @ embed_text(model, processor, text)
        best = int(np.argmax(scores))
        return float(scores[best]), best

    action, gone = match.groups()
    things = [vectors @ embed_text(model, processor, part.strip())
              for part in re.split(r"\\band\\b|,", gone) if part.strip()]
    ids, times = index["ids"], index["times"]
    # The video in which the things to disappear are seen most clearly.
    video = max(np.unique(ids),
                key=lambda v: sum(s[ids == v].max() for s in things))
    inside = np.flatnonzero(ids == video)
    last_seen = max(times[inside[np.argmax(s[inside])]] for s in things)
    later = inside[times[inside] > last_seen]
    if len(later) == 0:
        later = inside
    scores = vectors @ embed_text(model, processor, action.strip())
    best = int(later[np.argmax(scores[later])])
    return float(scores[best]), best


def search('''

path = Path("main.py")
code = path.read_text()
old = '''        scores = vectors @ embed_text(model, processor, query["text"])
        best = int(np.argmax(scores))
'''
new = '''        score, best = rank(model, processor, index, vectors, query["text"])
'''
if old not in code:
    raise SystemExit("main.py does not match, or is already patched.")
code = code.replace("import json\n", "import json\nimport re\n")
code = code.replace(old, new)
code = code.replace("round(float(scores[best]), 4)", "round(score, 4)")
code = code.replace("def search(", FUNCTION, 1)
path.write_text(code)
print("main.py updated")
