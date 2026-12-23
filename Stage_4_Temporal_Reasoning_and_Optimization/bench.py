import time
start = time.perf_counter()
import json, sys
from pathlib import Path
import numpy as np
import main, reject, order

index = np.load(Path(sys.argv[1]) / "index.npz")
vectors, ids, times = index["vectors"], index["ids"], index["times"]
queries = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
model, processor = main.load_model()
encode = lambda t: main.embed_text(model, processor, t)

def run(q):
    t = time.perf_counter()
    many = lambda ts: main.embed_many(model, processor, ts)
    best, scores = order.pick(vectors, ids, times, many, q["text"])
    reject.is_found(encode, vectors[best], q["text"], float(scores[best]), many)
    return 1000 * (time.perf_counter() - t)

run(queries[0])
cold = time.perf_counter() - start
for q in queries:  # warm-up pass
    run(q)
ms = [run(q) for _ in range(3) for q in queries]
print(json.dumps({"queries": len(queries), "passes": 3,
                  "cold_start_s": round(cold, 2),
                  "warm_median_ms": round(float(np.median(ms)), 1),
                  "warm_p95_ms": round(float(np.percentile(ms, 95)), 1),
                  "text_cache": False}, indent=2))
