"""Stage 1: search videos with natural language using CLIP.

python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json

The score in the answers is the cosine similarity between text and frame.
"""
import argparse
import os
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import reject
import order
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


def embed_many(model, processor, texts):
    if os.environ.get("BATCH_TEXT", "1") == "0":
        return np.stack([embed_text(model, processor, t) for t in texts])
    inputs = processor(text=list(texts), return_tensors="pt",
                       padding=True, truncation=True).to(DEVICE)
    with torch.no_grad():
        out = model.text_model(**inputs)
        return normalize(model.text_projection(out.pooler_output))


def to_image(frame):
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def views(image):
    """The full frame, then 8 overlapping square tiles (4 across, 2 down)."""
    width, height = image.size
    side = round(height * 0.6)
    boxes = [(int(x), int(y), int(x) + side, int(y) + side)
             for y in np.linspace(0, height - side, 2).round()
             for x in np.linspace(0, width - side, 4).round()]
    return [image] + [image.crop(box) for box in boxes]


def frame_scores(vectors, text_vector):
    """A frame scores as high as its best view. vectors: (frames, views, dim)."""
    return (vectors @ text_vector).max(axis=1)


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


def build_index(videos_dir, out_dir, batch_frames=1):
    paths = sorted(Path(videos_dir).glob("*.mp4"))
    if not paths:
        raise SystemExit(f"No MP4 files in {videos_dir}")
    model, processor = load_model()

    start = time.perf_counter()
    vectors, ids, files, numbers, times = [], [], [], [], []
    pending = []

    def flush():
        if pending:
            flat = [view for group in pending for view in group]
            out = embed_images(model, processor, flat)
            vectors.extend(out.reshape(len(pending), -1, out.shape[-1]))
            pending.clear()

    for path in paths:
        for number, seconds, image in sample_frames(path):
            pending.append(views(image))
            ids.append(path.stem)
            files.append(str(path.resolve()))
            numbers.append(number)
            times.append(seconds)
            if len(pending) >= batch_frames:
                flush()
    flush()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "index.npz", vectors=np.stack(vectors),
                        ids=ids, files=files, numbers=numbers, times=times)
    stats = {
        "model": MODEL,
        "weights_revision": getattr(model.config, "_commit_hash", None),
        "device": DEVICE,
        "sample_seconds": SAMPLE_SECONDS,
        "frames": len(times),
        "batch_frames": batch_frames,
        "views_per_frame": len(vectors[0]),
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


def search(index_dir, queries_file, out_file):
    index = np.load(Path(index_dir) / "index.npz")
    vectors = index["vectors"]
    queries = json.loads(Path(queries_file).read_text(encoding="utf-8"))
    model, processor = load_model()
    embed_text(model, processor, "warm up")  # not counted in latency

    answers, rows, latencies = [], [], []
    for query in queries:
        start = time.perf_counter()
        many = lambda texts: embed_many(model, processor, texts)
        best, scores = order.pick(vectors, index["ids"], index["times"],
                                  many, query["text"])
        answer = {
            "id": query["id"],
            "status": "FOUND",
            "video_id": str(index["ids"][best]),
            "time_s": round(float(index["times"][best]), 2),
            "score": round(float(scores[best]), 4),
        }
        answers.append(answer)
        label = (f"{answer['id']}  {answer['video_id']}  "
                 f"t={answer['time_s']}s  score={answer['score']}")
        rows.append((label, str(index["files"][best]), int(index["numbers"][best])))
        encode = lambda t: embed_text(model, processor, t)
        if not reject.is_found(encode, vectors[best], query["text"],
                               float(scores[best]), many):
            answers[-1] = {"id": query["id"], "status": "NOT_FOUND"}
            label = "NOT_FOUND " + label
            rows[-1] = (label, rows[-1][1], rows[-1][2])
        latencies.append(time.perf_counter() - start)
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
    p.add_argument("--batch-frames", type=int, default=1)
    p.add_argument("--out", required=True)
    p = commands.add_parser("search")
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "index":
        build_index(args.videos, args.out, args.batch_frames)
    else:
        search(args.index, args.queries, args.out)