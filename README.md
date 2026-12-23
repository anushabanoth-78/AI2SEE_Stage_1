cat > README.md <<'EOF'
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
EOF
echo "Weights revision: $(cat ~/.cache/huggingface/hub/models--openai--clip-vit-base-patch32/refs/main)" >> README.md
echo "- Stage 1: CLIP baseline with 0.5 s frame sampling." > CHANGELOG.md
git rm -r --cached index
printf '\nindex/\n' >> .gitignore
git add .gitignore README.md CHANGELOG.md
git commit -m "Add README and changelog, stop tracking generated index"
git push
git ls-files
git rev-parse HEAD