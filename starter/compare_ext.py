"""Ship decision: score candidate voices on the EXPANDED held-out set
(tts_common.HELDOUT_EXT — never used in any search), clean synthesis only,
exactly like the grader. Prints per-voice mean/min cosine + naturalness so we
only replace voice.pt if a candidate clearly wins.

    python compare_ext.py --reference_dir ../reference --voices ../voice.pt ../voice_v2.pt
"""
import argparse
import os
import glob

import numpy as np
import torch

import synth
import similarity as sim
import tts_common as tc

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


def score(voice_path, target, sents):
    v = synth.load_voice(voice_path)
    sims, nats = [], []
    for t in sents:
        w = synth.synthesize(t, v)
        sims.append(sim.similarity_to_target(w, target))
        nats.append(tc.naturalness_penalty(w, t))
    sims = np.array(sims)
    return sims, float(np.mean(nats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--voices", nargs="+", required=True)
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)

    target = (np.load(os.path.join(ART, "target_emb.npy"))
              if os.path.exists(os.path.join(ART, "target_emb.npy"))
              else sim.target_embedding(args.reference_dir))
    sents = tc.HELDOUT_EXT
    print(f"Expanded held-out: {len(sents)} sentences (never used in search)\n")

    results = []
    for vp in args.voices:
        sims, nat = score(vp, target, sents)
        results.append((vp, sims, nat))
        print(f"{os.path.basename(vp):16s} mean={sims.mean():.4f} min={sims.min():.4f} "
              f"std={sims.std():.4f} nat={nat:.4f}")

    if len(results) == 2:
        (a, sa, _), (b, sb, nb) = results
        dmean = sb.mean() - sa.mean()
        print(f"\n{os.path.basename(b)} vs {os.path.basename(a)}: "
              f"mean {dmean:+.4f} ({100*dmean/sa.mean():+.1f}%), min {sb.min()-sa.min():+.4f}")
        ship = dmean > 0.002 and nb < 0.15
        print("DECISION:", "SHIP the candidate" if ship else "KEEP the current voice.pt")


if __name__ == "__main__":
    main()
