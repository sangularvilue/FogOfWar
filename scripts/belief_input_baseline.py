"""How well does the v2 INPUT belief predict the hidden squares?

Arg-max of the feature planes 32-38 (the Rust tracker's marginals) on the
validation records ``fogchess.nn.train`` uses (``split_by_game(0.05,
seed)``, at most ``val_max`` records), compared with the network's belief
head numbers in the training log.

    python scripts/belief_input_baseline.py runs/data/e5e4_v2
"""

import json
import sys

import numpy as np
from fogchess.nn.data import load_data, unpack_mask


def main(data_dir: str, seed: int = 0, val_frac: float = 0.05, val_max: int = 20000) -> dict:
    data = load_data(data_dir)
    if data.features_version != 2:
        raise SystemExit("needs v2 data (belief planes)")
    _, val_idx = data.split_by_game(val_frac, seed=seed)
    rng = np.random.default_rng(seed + 1)
    if val_idx.size > val_max:
        val_idx = np.sort(rng.choice(val_idx, val_max, replace=False))
    p = data.planes[val_idx].astype(np.float32) / 255.0
    label = data.hidden_label[val_idx].astype(np.int64)
    hidden = unpack_mask(data.hidden_mask[val_idx])
    # classes: 0 empty (or own), 1..6 enemy P..K  <-  planes 38, 32..37
    probs = np.concatenate([p[:, 38:39], p[:, 32:38]], axis=1)
    pred = probs.argmax(1)
    occ = hidden & (label > 0)
    true_p = np.take_along_axis(probs, label[:, None], 1)[:, 0]
    status = p[:, 40, 0, 0]
    return {
        "records": int(val_idx.size),
        "hidden_squares": int(hidden.sum()),
        "input_belief_acc_hidden": float(((pred == label) & hidden).sum() / hidden.sum()),
        "baseline_empty": float(((label == 0) & hidden).sum() / hidden.sum()),
        "input_belief_recall_occupied": float(((pred == label) & occ).sum() / occ.sum()),
        "input_belief_nll_hidden": float(-np.log(np.clip(true_p, 1e-4, 1.0))[hidden].mean()),
        "status_exact": float((status == 1.0).mean()),
        "status_sampled": float((np.abs(status - 128 / 255) < 1e-3).mean()),
        "status_approximate": float((status == 0.0).mean()),
        "mean_log_states": float(p[:, 39, 0, 0].mean() * np.log(1e6)),
    }


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=2))
