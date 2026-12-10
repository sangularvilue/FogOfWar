#!/usr/bin/env bash
# Phase III smoke run: data -> train (CPU, ~12 min) -> evaluate.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
python -m fogchess.nn.gen_data --out runs/data/gg3k --games 3000 --teachers guardian greedy \
    --opening-random-plies 8 --opening-random-prob 0.5 --seed 1 --shard-games 500 --resume
python -m fogchess.nn.train --data runs/data/gg3k --out runs/train/gg3k_6x64 \
    --blocks 6 --channels 64 --batch-size 256 --lr 2e-3 --minutes 12 --log-every 200
python -m fogchess.nn.evaluate --checkpoint runs/train/gg3k_6x64/best.pt \
    --opponents random greedy guardian --games 200 --temperature 0 --seed 1 \
    --baseline guardian greedy --out runs/eval/gg3k_6x64_T0.json
