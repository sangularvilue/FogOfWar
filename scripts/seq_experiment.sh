#!/usr/bin/env bash
# The honest comparison: a sequence model on the raw observation stream vs
# the Round 2 ResNets (v1: 32 engineered planes, v2: 41 planes with belief),
# on the same 4,200 E5/E4 games and the same train/validation split.
#
# 1. Convert the Round 2 shards to the compact games format (verified by
#    replay) and the chess.com human games (docs/HUMAN_GAMES.md).
# 2. Train (one CPU thread each, sequentially; 3,000 steps each):
#    full   - the first architecture (--first-architecture), all 3,990
#             training games, belief head on
#    arch2  - the second architecture (ARCH2 below = the SeqConfig defaults)
#    nobel  - arch2 without the belief head (does the auxiliary target help?)
#    human  - arch2 pretrained 1,000 steps on the human games, then
#             fine-tuned 2,000 steps on the engine games (same total steps)
#    half   - arch2 on 1,995 of the training games (data scaling)
# 3. Evaluate: 200 colour-balanced games vs guardian and E4 bayes (the
#    Round 2 protocol: T = 0, seed 1), head-to-head vs the v2 ResNet, and
#    human-move top-1 on held-out human games.
#
# Usage: scripts/seq_experiment.sh [STAGE...]   (default: every stage)
# Paths: R2 = the Round 2 imitation shards, HUMAN = the chess.com JSONL.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
R2=${R2:-runs/data/e5e4_v2}
HUMAN=${HUMAN:-runs/human/chesscom_fow.jsonl}
V2=models/e5e4-imitation-v2-6x64/best.pt
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs/seq runs/eval runs/games
TRAIN=(--tokens 4096 --warmup 150 --lr 1e-3 --dropout 0.1 --value-blend 0.3 --belief-weight 0.5
       --threads 1 --seed 0 --eval-every 375 --log-every 50)
# arch2: per-square history pointers in the trunk, from x to attention
# policy logits, and two slot (board) layers without cross-attention instead
# of one with it (about the same cost per step); spelled out, = the defaults
ARCH2=(--square-link --pair-policy --decoder-layers 2 --no-decoder-cross)
EVAL=(--opponents guardian bayes --games 200 --temperature 0 --seed 1 --jobs 1 --threads 1)
stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(convert full arch2 nobel human half)

evaluate() {  # name checkpoint
    $PY -m fogchess.nn.evaluate --checkpoint "$2" "${EVAL[@]}" --out "runs/eval/seq_$1.json"
    $PY scripts/nn_head_to_head.py "$2" "$V2" --games 200 --out "runs/eval/seq_$1_vs_v2.json"
}

train() {  # name args...
    local name=$1
    shift
    $PY -m fogchess.seq.train --out "runs/seq/$name" "$@" "${TRAIN[@]}" > "runs/seq/$name.out" 2>&1
}

for s in "${stages[@]}"; do
    case $s in
    convert)
        [ -f runs/games/e5e4_v2/games.npz ] || $PY -m fogchess.seq.data imitation "$R2" runs/games/e5e4_v2
        [ -f runs/games/human/games.npz ] || $PY -m fogchess.seq.data human "$HUMAN" runs/games/human
        $PY -m fogchess.seq.data stats runs/games/e5e4_v2 > runs/seq/token_stats_e5e4.json
        $PY -m fogchess.seq.data stats runs/games/human > runs/seq/token_stats_human.json ;;
    full)
        [ -f runs/seq/e5e4_full/summary.json ] || train e5e4_full --games runs/games/e5e4_v2 --first-architecture --steps 3000
        evaluate full runs/seq/e5e4_full/best.pt ;;
    arch2)
        [ -f runs/seq/e5e4_arch2/summary.json ] || train e5e4_arch2 --games runs/games/e5e4_v2 "${ARCH2[@]}" --steps 3000
        evaluate arch2 runs/seq/e5e4_arch2/best.pt ;;
    nobel)
        train e5e4_arch2_nobelief --games runs/games/e5e4_v2 "${ARCH2[@]}" --no-belief --steps 3000
        evaluate arch2_nobelief runs/seq/e5e4_arch2_nobelief/best.pt ;;
    human)
        train human_arch2_pre --games runs/games/human "${ARCH2[@]}" --steps 1000
        train e5e4_arch2_humanft --games runs/games/e5e4_v2 --init runs/seq/human_arch2_pre/last.pt --steps 2000
        evaluate arch2_humanft runs/seq/e5e4_arch2_humanft/best.pt
        $PY scripts/human_move_agreement.py runs/games/human runs/seq/e5e4_full/best.pt runs/seq/e5e4_arch2/best.pt \
            runs/seq/human_arch2_pre/last.pt runs/seq/e5e4_arch2_humanft/best.pt "$V2" \
            --out runs/eval/seq_human_top1.json ;;
    half)
        train e5e4_arch2_half --games runs/games/e5e4_v2 "${ARCH2[@]}" --train-games 1995 --steps 3000
        evaluate arch2_half runs/seq/e5e4_arch2_half/best.pt ;;
    *) echo "unknown stage $s" >&2; exit 2 ;;
    esac
done
