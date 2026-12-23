# Author: Banoth Anusha <banoth.anusha.22031@gmail.com>
"""Check CLIP's top 5 frames for each query with BLIP image-text matching."""
import json

import cv2
import numpy as np
import torch
from transformers import BlipForImageTextRetrieval, BlipProcessor

import main

NAME = "Salesforce/blip-itm-base-coco"

index = np.load("index_tiles/index.npz")
queries = json.load(open("queries_stage3.json"))
clip, clip_processor = main.load_model()
blip = BlipForImageTextRetrieval.from_pretrained(NAME).eval()
blip_processor = BlipProcessor.from_pretrained(NAME)


def read_frame(i):
    video = cv2.VideoCapture(str(index["files"][i]))
    video.set(cv2.CAP_PROP_POS_FRAMES, int(index["numbers"][i]))
    ok, frame = video.read()
    video.release()
    if not ok:
        raise SystemExit(f"Cannot read frame {i}")
    return main.to_image(frame)


def match_probability(image, text):
    """Best match over the full frame and its tiles."""
    images = main.views(image)
    inputs = blip_processor(images=images, text=[text] * len(images),
                            return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = blip(**inputs).itm_score
    return float(logits.softmax(dim=1)[:, 1].max())


results = {}
for query in queries:
    vector = main.embed_text(clip, clip_processor, query["text"])
    scores = main.frame_scores(index["vectors"], vector)
    candidates = []
    for i in np.argsort(-scores, kind="stable")[:5]:
        candidates.append({
            "video_id": str(index["ids"][i]),
            "time_s": round(float(index["times"][i]), 2),
            "score": round(float(scores[i]), 4),
            "match": round(match_probability(read_frame(i), query["text"]), 4),
        })
    results[query["id"]] = candidates
    best = max(candidates, key=lambda c: c["match"])
    print(query["id"], best["video_id"], best["time_s"], best["match"], flush=True)

json.dump(results, open("signals.json", "w"), indent=2)
