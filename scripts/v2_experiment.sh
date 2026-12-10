#!/usr/bin/env bash
# Phase III, round 2: imitate E5/E4 with v1 vs v2 (belief) features.
#
# 1. One dataset, recorded with v2 planes (v1 = its first 32 planes):
#    teachers E5 `search` (cheaper config: 16 worlds, 256 king-danger worlds,
#    30k belief states; ~2.8x faster than the default, -61 [-162, +29] Elo
#    head-to-head) and E4 `bayes` (30k belief states); each colour's teacher
#    drawn from [E5, E5, E4]; opening randomisation; both colours recorded.
# 2. Two 6x64 networks, identical architecture / steps / seed / data order,
#    trained concurrently (one CPU thread each): --features 1 and --features 2.
# 3. Colour-balanced evaluation (200 games each) of both and of the starter
#    network vs random, guardian, bayes and search; the teachers vs guardian
#    for reference; v2 vs v1 head-to-head.
#
# Uses at most 3 cores (the machine is shared). Results: runs/v2exp/.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p runs/v2exp runs/eval

E5="search:worlds=16,kcworlds=256,states=30000"
E4="bayes:states=30000"
DATA=runs/data/e5e4_v2

python -m fogchess.nn.gen_data --out "$DATA" --games 6000 --threads 3 \
    --teachers "$E5" "$E5" "$E4" --opening-random-plies 8 --opening-random-prob 0.5 \
    --seed 2026 --shard-games 200 --features 2 --belief-states 20000 --resume
# (the reported run was stopped after the time budget; the completed shards are the dataset)

TRAIN=(--data "$DATA" --blocks 6 --channels 64 --batch-size 256 --lr 2e-3 --steps 5000 --warmup 200
       --value-blend 0.3 --belief-weight 0.5 --threads 1 --log-every 200 --seed 0)
python -m fogchess.nn.train "${TRAIN[@]}" --features 2 --out runs/train/e5e4_v2_6x64 > runs/v2exp/train_v2.log 2>&1 &
python -m fogchess.nn.train "${TRAIN[@]}" --features 1 --out runs/train/e5e4_v1_6x64 > runs/v2exp/train_v1.log 2>&1 &
wait

EVAL=(--opponents random guardian bayes search --games 200 --temperature 0 --seed 1 --jobs 3)
python -m fogchess.nn.evaluate --checkpoint models/starter-imitation-6x64/best.pt "${EVAL[@]}" \
    --out runs/eval/v2exp_starter.json
python -m fogchess.nn.evaluate --checkpoint runs/train/e5e4_v1_6x64/best.pt "${EVAL[@]}" \
    --out runs/eval/v2exp_v1.json
python -m fogchess.nn.evaluate --checkpoint runs/train/e5e4_v2_6x64/best.pt "${EVAL[@]}" \
    --out runs/eval/v2exp_v2.json
python -m fogchess.nn.evaluate --checkpoint runs/train/e5e4_v2_6x64/best.pt --opponents guardian \
    --games 200 --temperature 0 --seed 1 --jobs 3 --baseline "$E5" "$E4" --out runs/eval/v2exp_teachers.json
python scripts/belief_input_baseline.py "$DATA" > runs/v2exp/belief_baseline.json
python scripts/nn_head_to_head.py runs/train/e5e4_v2_6x64/best.pt runs/train/e5e4_v1_6x64/best.pt \
    --games 200 --out runs/eval/v2exp_h2h_v2_vs_v1.json
# Shipped: models/e5e4-imitation-v2-6x64/ = runs/train/e5e4_v2_6x64/{best.pt,summary.json}
