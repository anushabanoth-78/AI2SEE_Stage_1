"""Save the top 5 frames per query using the unchanged code in main.py."""
import json
from pathlib import Path

import numpy as np

import main

index = np.load("index/index.npz")
queries = json.loads(Path("queries_stage2.json").read_text(encoding="utf-8"))
model, processor = main.load_model()

results, rows = {}, []
for query in queries:
    scores = index["vectors"] @ main.embed_text(model, processor, query["text"])
    results[query["id"]] = []
    for place, i in enumerate(np.argsort(-scores, kind="stable")[:5], 1):
        video, seconds = str(index["ids"][i]), round(float(index["times"][i]), 2)
        score = round(float(scores[i]), 4)
        results[query["id"]].append(
            {"rank": place, "video_id": video, "time_s": seconds, "score": score})
        rows.append((f"{query['id']} #{place} {video} t={seconds}s {score}",
                     str(index["files"][i]), int(index["numbers"][i])))

Path("baseline_top5.json").write_text(json.dumps(results, indent=2))
main.contact_sheet(rows, "baseline_top5.jpg")