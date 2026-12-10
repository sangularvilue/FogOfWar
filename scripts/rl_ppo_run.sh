#!/usr/bin/env bash
# Phase IV: PPO fine-tuning of the E5/E4 imitation network (v2 planes, 6x64)
# on fogchess.VecEnv against a small league, then evaluation.
#
#   scripts/rl_ppo_run.sh [train|eval|all]      (default: all)
#
# Environment overrides (defaults = the reported run on 2 CPU cores):
#   OUT=runs/rl/ppo_e5e4_v2   MINUTES=150   THREADS=2   JOBS=2   DEVICE=auto
#   ENVS=64   ROLLOUT=32   MINIBATCH=512   LR=3e-5   SEED=1   GAMES=200
#   INIT=models/e5e4-imitation-v2-6x64/best.pt (start network and KL anchor)
#
# League: E4 `bayes` (30k states, base weight 3), guardian (1), E5 `search`
# (cheap config, 1) inside the env, plus the imitation init (pinned) and the
# 4 most recent learner snapshots (every 25 iterations) as external
# opponents (30% of the games); PFSP weights by the learner's recent score.
#
# Evaluation: the final network vs guardian, bayes and search (registry
# defaults, the Round 2 settings: arg-max play, seed 1, 200 colour-balanced
# games) and head-to-head vs the init network.
#
# On an Apple-silicon Mac (MPS picked automatically), e.g.:
#   THREADS=8 JOBS=8 ENVS=256 MINIBATCH=2048 LR=6e-5 MINUTES=240 scripts/rl_ppo_run.sh
# (see python/README.md, "Reinforcement learning").
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

STAGE=${1:-all}
OUT=${OUT:-runs/rl/ppo_e5e4_v2}
MINUTES=${MINUTES:-150}
THREADS=${THREADS:-2}
JOBS=${JOBS:-2}
DEVICE=${DEVICE:-auto}
ENVS=${ENVS:-64}
ROLLOUT=${ROLLOUT:-32}
MINIBATCH=${MINIBATCH:-512}
LR=${LR:-3e-5}
SEED=${SEED:-1}
GAMES=${GAMES:-200}
INIT=${INIT:-models/e5e4-imitation-v2-6x64/best.pt}
mkdir -p "$OUT" runs/eval

if [[ $STAGE == train || $STAGE == all ]]; then
    python -m fogchess.rl.ppo --init "$INIT" --out "$OUT" --minutes "$MINUTES" \
        --envs "$ENVS" --rollout "$ROLLOUT" --epochs 2 --minibatch "$MINIBATCH" \
        --lr "$LR" --lr-final-frac 0.3 --value-warmup 5 --warmup-lr 2e-4 \
        --vf-coef 0.5 --ent-coef 0.003 --kl-coef 0.1 --kl-coef-final 0.02 --target-kl 0.03 \
        --belief-coef 0.25 \
        --engines "bayes:states=30000@3" "guardian@1" "search:worlds=16,kcworlds=256,states=30000@1" \
        --league-init --snapshot-every 25 --snapshot-share 0.3 --max-snapshots 4 \
        --threads "$THREADS" --torch-threads "$THREADS" --device "$DEVICE" --seed "$SEED" \
        2>&1 | tee "$OUT/train.log"
fi

if [[ $STAGE == eval || $STAGE == all ]]; then
    python -m fogchess.nn.evaluate --checkpoint "$OUT/best.pt" --opponents guardian bayes search \
        --games "$GAMES" --temperature 0 --seed 1 --jobs "$JOBS" --out "runs/eval/$(basename "$OUT").json"
    python scripts/nn_head_to_head.py "$OUT/best.pt" "$INIT" --games "$GAMES" \
        --out "runs/eval/$(basename "$OUT")_vs_init.json"
fi
