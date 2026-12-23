"""Stage 1: search videos with natural language using CLIP.

python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json

The score in the answers is the cosine similarity between text and frame.
"""
import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_SECONDS = 0.5


def load_model():
    model = CLIPModel.from_pretrained(MODEL).to(DEVICE).eval()
    return model, CLIPProcessor.from_pretrained(MODEL)


def normalize(tensor):
    x = tensor.cpu().numpy()
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def embed_images(model, processor, images):
    inputs = processor(images=images, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model.vision_model(pixel_values=inputs["pixel_values"])
        return normalize(model.visual_projection(out.pooler_output))


def embed_text(model, processor, text):
    inputs = processor(text=[text], return_tensors="pt",
                       padding=True, truncation=True).to(DEVICE)
    with torch.no_grad():
        out = model.text_model(**inputs)
        return normalize(model.text_projection(out.pooler_output))[0]


def to_image(frame):
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def sample_frames(path):
    """Yield (frame_number, time_in_seconds, image)."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * SAMPLE_SECONDS))
    number = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if number % step == 0:
            yield number, number / fps, to_image(frame)
        number += 1
    video.release()


def build_index(videos_dir, out_dir):
    paths = sorted(Path(videos_dir).glob("*.mp4"))
    if not paths:
        raise SystemExit(f"No MP4 files in {videos_dir}")
    model, processor = load_model()

    start = time.perf_counter()
    vectors, ids, files, numbers, times, batch = [], [], [], [], [], []
    for path in paths:
        for number, seconds, image in sample_frames(path):
            batch.append(image)
            ids.append(path.stem)
            files.append(str(path.resolve()))
            numbers.append(number)
            times.append(seconds)
            if len(batch) == 16:
                vectors.append(embed_images(model, processor, batch))
                batch = []
    if batch:
        vectors.append(embed_images(model, processor, batch))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "index.npz", vectors=np.vstack(vectors),
                        ids=ids, files=files, numbers=numbers, times=times)
    stats = {
        "model": MODEL,
        "weights_revision": getattr(model.config, "_commit_hash", None),
        "device": DEVICE,
        "sample_seconds": SAMPLE_SECONDS,
        "frames": len(times),
        "index_bytes": (out / "index.npz").stat().st_size,
        "indexing_seconds": round(time.perf_counter() - start, 2),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def contact_sheet(rows, path):
    """rows: list of (label, video_file, frame_number)."""
    width, height, bar = 480, 270, 24
    sheet = Image.new("RGB", (width * 2, (height + bar) * ((len(rows) + 1) // 2)),
                      "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, video_file, number) in enumerate(rows):
        video = cv2.VideoCapture(video_file)
        video.set(cv2.CAP_PROP_POS_FRAMES, number)
        ok, frame = video.read()
        video.release()
        x, y = (i % 2) * width, (i // 2) * (height + bar)
        draw.text((x + 6, y + 6), label, fill="black")
        if ok:
            sheet.paste(to_image(frame).resize((width, height)), (x, y + bar))
    sheet.save(path, quality=90)


def rank(model, processor, index, vectors, text):
    """Return (score, frame position). Handles 'X after Y is/are gone'."""
    match = re.match(r"(.+?)\bafter\b(.+?)\b(?:is|are|has|have) (?:gone|left)\W*$",
                     text, re.IGNORECASE)
    if not match:
        scores = vectors @ embed_text(model, processor, text)
        best = int(np.argmax(scores))
        return float(scores[best]), best

    action, gone = match.groups()
    things = [vectors @ embed_text(model, processor, part.strip())
              for part in re.split(r"\band\b|,", gone) if part.strip()]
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


def search(index_dir, queries_file, out_file):
    index = np.load(Path(index_dir) / "index.npz")
    vectors = index["vectors"]
    queries = json.loads(Path(queries_file).read_text(encoding="utf-8"))
    model, processor = load_model()
    embed_text(model, processor, "warm up")  # not counted in latency

    answers, rows, latencies = [], [], []
    for query in queries:
        start = time.perf_counter()
        score, best = rank(model, processor, index, vectors, query["text"])
        latencies.append(time.perf_counter() - start)
        answer = {
            "id": query["id"],
            "status": "FOUND",
            "video_id": str(index["ids"][best]),
            "time_s": round(float(index["times"][best]), 2),
            "score": round(score, 4),
        }
        answers.append(answer)
        label = (f"{answer['id']}  {answer['video_id']}  "
                 f"t={answer['time_s']}s  score={answer['score']}")
        rows.append((label, str(index["files"][best]), int(index["numbers"][best])))
        print(label)

    Path(out_file).write_text(json.dumps(answers, indent=2))
    contact_sheet(rows, Path(out_file).with_name("contact_sheet.jpg"))
    if latencies:
        print(f"Mean warm query latency: {1000 * np.mean(latencies):.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("index")
    p.add_argument("--videos", required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser("search")
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "index":
        build_index(args.videos, args.out)
    else:
        search(args.index, args.queries, args.out)