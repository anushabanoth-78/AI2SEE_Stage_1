# AI2SEE Assessment: Natural-Language Video Search

Search videos with a text query using **CLIP ViT-B/32**. The program returns the video and timestamp of the best match, or `NOT_FOUND` (from Stage 3).

## Stages

| Stage | What was done | Files | Submitted commit |
|---|---|---|---|
| [1. Semantic video retrieval](Stage_1_Semantic_Video_Retrieval/) | Baseline: one frame every 0.5 s | [Code](Stage_1_Semantic_Video_Retrieval/main.py) · [Answers](Stage_1_Semantic_Video_Retrieval/answers.json) · [Contact sheet](Stage_1_Semantic_Video_Retrieval/contact_sheet.jpg) | [`4fcf239`](https://github.com/anushabanoth-78/AI2SEE_Stage_1/tree/4fcf239ac82ed6adc6b609e743a890636a2db61f) |
| [2. Small objects and interactions](Stage_2_Small_Objects_and_Interactions/) | Full frame plus 8 overlapping tiles | [Code](Stage_2_Small_Objects_and_Interactions/main.py) · [Before](Stage_2_Small_Objects_and_Interactions/baseline_answers.json) · [After](Stage_2_Small_Objects_and_Interactions/after_answers.json) | [`56b1283`](https://github.com/anushabanoth-78/AI2SEE_Stage_1/tree/56b128395cf0bbe1807760d595ba1ea3024c53c5) |
| [3. Negative queries](Stage_3_Negative_Queries_and_Research/) | Rejection using a colour-swap check | [Code](Stage_3_Negative_Queries_and_Research/reject.py) · [Before](Stage_3_Negative_Queries_and_Research/before_answers.json) · [After](Stage_3_Negative_Queries_and_Research/answers.json) · [Notes](Stage_3_Negative_Queries_and_Research/REJECTION_NOTES.md) | [`9409194`](https://github.com/anushabanoth-78/AI2SEE_Stage_1/tree/9409194df3d6d8413c0425ec9d09bfed9dbcd8bb) |
| [4. Temporal reasoning and optimization](Stage_4_Temporal_Reasoning_and_Optimization/) | "Before/after" queries and batched text encoding | [Code](Stage_4_Temporal_Reasoning_and_Optimization/order.py) · [Answers](Stage_4_Temporal_Reasoning_and_Optimization/answers.json) · [Report](Stage_4_Temporal_Reasoning_and_Optimization/REPORT.md) | [`a092b49`](https://github.com/anushabanoth-78/AI2SEE_Stage_1/tree/a092b49abfc14cac397d581a3e2865aa5c556722) |

## How it works
1. Sample one frame every 0.5 s.
2. Encode each frame (and, from Stage 2, its tiles) with CLIP.
3. Encode the text query and rank frames by cosine similarity.
4. Apply the ordering and rejection rules (later stages).

## Run
Go into a stage folder, put that stage's MP4 files in `videos/`, then:

```bash
pip install -r requirements.txt
python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

## Key results

| Stage | Result |
|---|---|
| 1 | Q01–Q04 looked correct; Q05 was wrong (event order) |
| 2 | Q08 fixed, Q10 regressed; indexing time rose from 54 s to 241 s |
| 3 | Absent queries rejected: 0/4 → 2/4; present queries lost: 0/16 → 3/16 |
| 4 | Warm median latency: 163 ms → 100 ms with identical answers (CPU) |

## Limitations
- CLIP scores single frames, so actions and event order are hard.
- The evaluation sets are very small.
- The ordering margin is untuned.

## References
- [CLIP paper (Radford et al., 2021)](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf)
- [OpenAI: CLIP](https://openai.com/index/clip/)
- [Model: openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)

## Notes
AI assistance was used for code and analysis. Videos are not included in this repository.
