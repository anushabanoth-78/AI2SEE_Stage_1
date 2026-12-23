"""Handle 'before X' and 'after X' queries using frame times."""
import re
import numpy as np

MARGIN = 0.02  # frames this close to a video's best count as the event (untuned)

def parse(text):
    t = text.strip().rstrip(".")
    m = re.match(r"(?i)^after (.+?), (.+)$", t)
    if m:
        return m[2], "after", m[1]
    m = re.match(r"(?i)^(.+?),? (before|after) (.+)$", t)
    return (m[1], m[2].lower(), m[3]) if m else None

def pick(vectors, ids, times, many, text):
    """Return (best_frame, full_query_scores)."""
    full = (vectors @ many([text])[0]).max(axis=1)
    parts = parse(text)
    if not parts:
        return int(np.argmax(full)), full
    target, relation, event = parts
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
