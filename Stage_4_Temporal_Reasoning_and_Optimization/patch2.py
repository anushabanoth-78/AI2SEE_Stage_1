from pathlib import Path

def patch(name, pairs):
    p = Path(name)
    s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, f"{name}: not found: {old}"
        s = s.replace(old, new)
    p.write_text(s)

patch("main.py", [
("import argparse\n", "import argparse\nimport os\n"),
("import reject\n", "import reject\nimport order\n"),
("def to_image(frame):", '''def embed_many(model, processor, texts):
    if os.environ.get("BATCH_TEXT", "1") == "0":
        return np.stack([embed_text(model, processor, t) for t in texts])
    inputs = processor(text=list(texts), return_tensors="pt",
                       padding=True, truncation=True).to(DEVICE)
    with torch.no_grad():
        out = model.text_model(**inputs)
        return normalize(model.text_projection(out.pooler_output))


def to_image(frame):'''),
('        scores = frame_scores(vectors, embed_text(model, processor, query["text"]))\n        best = int(np.argmax(scores))\n',
 '        many = lambda texts: embed_many(model, processor, texts)\n        best, scores = order.pick(vectors, index["ids"], index["times"],\n                                  many, query["text"])\n'),
("float(scores[best])):\n", "float(scores[best]), many):\n"),
])

patch("reject.py", [
("def colour_gap(encode, frame, text):", "def colour_gap(encode, frame, text, many=None):"),
('    own = float((frame @ encode(text)).max())\n    gap = -1.0\n', '    texts = [text]\n'),
('            gap = max(gap, float((frame @ encode(swapped)).max()) - own)\n    return gap\n',
 '            texts.append(swapped)\n    many = many or (lambda ts: np.stack([encode(t) for t in ts]))\n    scores = (many(texts) @ frame.T).max(axis=1)\n    return float((scores[1:] - scores[0]).max()) if len(texts) > 1 else -1.0\n'),
("def is_found(encode, frame, text, score):", "def is_found(encode, frame, text, score, many=None):"),
("decide(score, colour_gap(encode, frame, text),", "decide(score, colour_gap(encode, frame, text, many),"),
])

patch("bench.py", [
("import main, reject\n", "import main, reject, order\n"),
('    scores = main.frame_scores(vectors, encode(q["text"]))\n    best = int(np.argmax(scores))\n',
 '    many = lambda ts: main.embed_many(model, processor, ts)\n    best, scores = order.pick(vectors, ids, times, many, q["text"])\n'),
("float(scores[best]))\n", "float(scores[best]), many)\n"),
('vectors = index["vectors"]\n', 'vectors, ids, times = index["vectors"], index["ids"], index["times"]\n'),
])
print("patched")
