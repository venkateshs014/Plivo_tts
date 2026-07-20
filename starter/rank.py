"""Stage A — rank the 54 stock voices against the target and establish the
BASELINE (best single stock voice, scored the same way the graders will).

Also caches the target embedding and, for every stock voice, its per-sentence
Resemblyzer embedding + naturalness — reused by later stages.

    python rank.py --reference_dir ../reference
"""
import argparse
import json
import os

import numpy as np
import torch

import synth
import similarity as sim
import tts_common as tc

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


def _cos(a, b):
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--sentences", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(ART, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 4)

    target = sim.target_embedding(args.reference_dir)
    np.save(os.path.join(ART, "target_emb.npy"), target)

    sentences = tc.SEARCH_SENTENCES[:args.sentences]
    voices = synth.stock_voices()
    print(f"scoring {len(voices)} stock voices on {len(sentences)} sentences ...")

    rows = []
    for name, v in voices.items():
        sims, pens = [], []
        for t in sentences:
            w = tc.synth_cached(t, v)
            e = sim.embed_wav_array(w, tc.SR)
            sims.append(_cos(e, target))
            pens.append(tc.naturalness_penalty(w, t))
        sims = np.array(sims)
        row = {
            "name": name,
            "sim_mean": float(sims.mean()),
            "sim_min": float(sims.min()),
            "sim_std": float(sims.std()),
            "nat_pen": float(np.mean(pens)),
            # robust score used for ranking: reward mean, punish inconsistency
            "robust": float(sims.mean() - 0.6 * sims.std()),
        }
        rows.append(row)
        print(f"  {name:16s} mean={row['sim_mean']:.4f} min={row['sim_min']:.4f} "
              f"nat={row['nat_pen']:.3f}")

    rows.sort(key=lambda r: r["sim_mean"], reverse=True)
    with open(os.path.join(ART, "ranking.json"), "w") as f:
        json.dump({"sentences": sentences, "ranking": rows}, f, indent=2)

    print("\n=== TOP 10 by mean similarity ===")
    for r in rows[:10]:
        print(f"  {r['name']:16s} mean={r['sim_mean']:.4f} "
              f"min={r['sim_min']:.4f} std={r['sim_std']:.4f} nat={r['nat_pen']:.3f}")

    best = rows[0]
    torch.save(voices[best["name"]], os.path.join(ART, "baseline_best.pt"))
    print(f"\nBASELINE (best single voice) = {best['name']}  "
          f"mean_sim={best['sim_mean']:.4f}  -> artifacts/baseline_best.pt")
    print("Saved artifacts/ranking.json, target_emb.npy, baseline_best.pt")


if __name__ == "__main__":
    main()
