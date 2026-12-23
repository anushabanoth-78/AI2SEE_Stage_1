# Author: Banoth Anusha <banoth.anusha.22031@gmail.com>
"""Decide NOT_FOUND: score cut-off plus a colour-swap check.

python reject.py index_tiles queries_stage3.json labels.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).with_name("rejection.json")
COLOURS = ["red", "orange", "yellow", "green", "blue", "pink",
           "white", "black", "silver"]


def colour_gap(encode, frame, text, many=None):
    """How much better the best wrong-colour wording matches than the query."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    texts = [text]
    for colour in words & set(COLOURS):
        for other in set(COLOURS) - words:
            swapped = re.sub(rf"\b{colour}\b", other, text, flags=re.IGNORECASE)
            texts.append(swapped)
    many = many or (lambda ts: np.stack([encode(t) for t in ts]))
    scores = (many(texts) @ frame.T).max(axis=1)
    return float((scores[1:] - scores[0]).max()) if len(texts) > 1 else -1.0


def decide(score, gap, threshold, margin):
    return score >= threshold and gap <= margin


def is_found(encode, frame, text, score, many=None):
    if not CONFIG.exists():
        return True
    rule = json.loads(CONFIG.read_text())
    return decide(score, colour_gap(encode, frame, text, many),
                  rule["threshold"], rule["margin"])


def calibrate(index_dir, queries_file, labels_file):
    import main
    index = np.load(Path(index_dir) / "index.npz")
    vectors = index["vectors"]
    labels = json.loads(Path(labels_file).read_text())
    model, processor = main.load_model()

    def encode(text):
        return main.embed_text(model, processor, text)

    rows = []
    for query in json.loads(Path(queries_file).read_text(encoding="utf-8")):
        label = labels[query["id"]]
        if label not in ("present", "absent"):
            raise SystemExit(f"Label {query['id']} as present or absent first.")
        scores = main.frame_scores(vectors, encode(query["text"]))
        best = int(np.argmax(scores))
        rows.append((query["id"], label == "present", float(scores[best]),
                     colour_gap(encode, vectors[best], query["text"])))

    tune = [r for r in rows if int(r[0][1:]) % 4 in (1, 2)]
    held = [r for r in rows if int(r[0][1:]) % 4 in (3, 0)]

    def counts(part, threshold, margin):
        kept = [(present, decide(s, g, threshold, margin))
                for _, present, s, g in part]
        return {"genuine_kept": sum(p and f for p, f in kept),
                "genuine_total": sum(p for p, _ in kept),
                "absent_rejected": sum(not p and not f for p, f in kept),
                "absent_total": sum(not p for p, _ in kept)}

    def quality(rule):
        c = counts(tune, *rule)
        return (c["genuine_kept"] / max(1, c["genuine_total"])
                + c["absent_rejected"] / max(1, c["absent_total"]))

    cuts = [0.0] + [s - 1e-6 for _, _, s, _ in tune]
    threshold, margin = max(((t, m) for t in sorted(cuts)
                             for m in (1.0, 0.02, 0.01, 0.005, 0.0)), key=quality)
    CONFIG.write_text(json.dumps({"threshold": threshold, "margin": margin}))
    print("threshold", round(threshold, 4), "margin", margin)
    print("tuned on tuning set:    ", counts(tune, threshold, margin))
    print("checked on held-out set:", counts(held, threshold, margin))


if __name__ == "__main__":
    calibrate(*sys.argv[1:4])
