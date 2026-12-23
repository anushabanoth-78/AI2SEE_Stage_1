# Stage 4: Repeated search

## Setup
CPU only. CLIP ViT-B/32, one frame every 0.5 s, 9 views per frame, 24 public queries.

## Index
480 frames; build time 249.16 s (includes feature extraction, excludes model load); size 8,235,916 bytes.

## Bottleneck and change
The colour-swap check encoded each reworded query separately. The change encodes them in one batch. BATCH_TEXT=0 gives the baseline; both runs use the same index, queries and ordering logic.

| Search | Cold start (s) | Warm median (ms) | Warm p95 (ms) |
|---|---|---|---|
| Baseline | 8.49 | 163.2 | 270.2 |
| Batched | 8.25 | 99.6 | 174.5 |

One warm-up pass, then 3 timed passes, each query timed alone. No text or result caching; frame features are precomputed. Cold start runs from script start (imports, index and model load) to the end of the first query. Model weights were already downloaded.

## Evidence quality
Baseline and batched answers were identical.

## Ordering queries
A text rule splits "before" and "after" queries, then filters frames by time within the best-matching video. Its 0.02 event margin is untuned.

## Failure analyses
TODO 1:
TODO 2:

## AI log: rejected suggestion
The AI suggested batching 8 frames during indexing. Measured once each: 289.42 s batched against 249.16 s unbatched, with a maximum feature difference of 2.4e-07. I rejected it.
