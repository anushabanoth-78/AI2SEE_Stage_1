# AI2SEE Stage 1: Natural-language video search

## Setup and run
    pip install -r requirements.txt
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

## Method
CLIP ViT-B/32 embeds one frame every 0.5 s. Sparser sampling can miss short
actions, and two 1-minute videos are cheap to index.
The score is the cosine similarity between the query and the frame.

## Measurements (CPU)
- Frames: 240
- Index size: 458,836 bytes
- Indexing time: 27.39 s
- Mean warm query latency: 20.9 ms

## Results (checked on the contact sheet)
Q01 to Q04 show the requested content. Q05 is wrong: at V2 19.0 s the bus is still there.
Hypothesis: single-frame CLIP cannot reason about "after", and the word "bus"
pulls the match towards bus frames.
Test: "a pedestrian walking across the foreground" returned V2 52.0 s instead.
The submitted answers are the unchanged baseline output.

## Agent log
- Instruction: I asked an AI assistant to write CLIP indexing and search code.
- Check: I viewed the contact sheet and tested Q05 without the "after" condition.
- Decision: keep the baseline and treat event order as a later improvement.

Footage attribution: see CREDIT.txt.
Weights revision: 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268

## Stage 2: prediction (written before the change)
Q08 failed. My explanation: the dispensers look very small, so CLIP could not recognise them.
Prediction: with tiling, Q08 will find the table in V3, but indexing time and index size may get worse.
An AI assistant suggested the cause and the change. I checked the V3 video and agreed.

## Stage 2: results after tiling
Change: each sampled frame is searched as the full frame plus 8 overlapping tiles.
Run: python main.py index --videos videos --out index_tiles
Then: python main.py search --index index_tiles --queries queries_stage2.json --out after_answers.json
Ranked frames: baseline_top5.json (before) and after_top5.json (after).

Top result, checked by eye:
- Fixed: Q08 (V4 11.5 s before, V3 33.0 s after), as predicted.
- Regression: Q10 (correct at V3 0.0 s before, not clearly correct at V3 37.0 s after).
- Look right: Q01-Q04, Q06, Q09.
- Still wrong: Q05, Q11, Q13. Not clearly shown: Q07, Q12.

Cost (CPU): indexing 54.49 s to 240.99 s; index 916,390 to 8,235,934 bytes;
mean query latency 28.0 ms to 31.6 ms.
Scores before and after are not directly comparable (best of 9 views).
Limit: single frames cannot show actions such as getting up or reaching.
Test: python test_tiles.py (checks tile coverage and best-view scoring).
AI use: an AI assistant wrote the tiling code and test and helped check frames.

## Stage 3: NOT_FOUND
Rule, split, results and limits: see REJECTION_NOTES.md.
Tune: python reject.py index_tiles queries_stage3.json labels.json
Search: python main.py search --index index_tiles --queries queries_stage3.json --out answers.json
Compare: before_answers.json (before) and answers.json (after).
Tests: python test_tiles.py and python test_reject.py
Agent log: AI assistance was used for code and analysis. An earlier six-question
calibration plan (calibration.json) was not used; labels.json replaced it.
