from pathlib import Path
p = Path("order.py")
s = p.read_text()
start = s.index("    target, relation, event = parts")
p.write_text(s[:start] + '''    target, relation, event = parts
    event, gone = re.subn(r"(?i) (is|are|has|have) (gone|left)$", "", event)
    events = re.split(r"(?i) and ", event) if gone else [event]
    tv, *evs = many([target] + events)
    idx = np.flatnonzero(ids == ids[np.argmax(full)])
    anchors = []
    for v in evs:
        score = (vectors[idx] @ v).max(axis=1)
        hits = times[idx][score >= score.max() - MARGIN]
        anchors.append(hits.max() if gone else hits.min())
    anchor = max(anchors)
    ok = idx[times[idx] < anchor] if relation == "before" else idx[times[idx] > anchor]
    if not len(ok):
        return int(np.argmax(full)), full
    return int(ok[np.argmax((vectors[ok] @ tv).max(axis=1))]), full
''')
