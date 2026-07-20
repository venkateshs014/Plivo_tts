"""Empirical confirmation of PS hint (b): "the 256 style dimensions may not
all do the same kind of work — investigate. Perturb halves separately."

We take a clean base voice and, at matched perturbation energy, perturb ONLY
the first half (dims 0:128, decoder/timbre per source) vs ONLY the second half
(dims 128:256, predictor/prosody per source), then measure:
  - change in Resemblyzer similarity to target  (does timbre move?)
  - change in naturalness penalty                (does intelligibility break?)

Expectation from kokoro/model.py: first half moves TIMBRE (similarity),
second half moves PROSODY/DURATION (naturalness/intelligibility). This script
proves it on THIS model rather than trusting the source read.

    python probe_halves.py --reference_dir ../reference
"""
import argparse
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
    ap.add_argument("--base", default=os.path.join(ART, "baseline_best.pt"))
    ap.add_argument("--mags", default="0.05,0.1,0.2")
    ap.add_argument("--trials", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)

    if os.path.exists(args.base):
        base = synth.load_voice(args.base)
    else:
        base = synth.load_voice("../kokoro_assets/voices/af_heart.pt")
    target = (np.load(os.path.join(ART, "target_emb.npy"))
              if os.path.exists(os.path.join(ART, "target_emb.npy"))
              else sim.target_embedding(args.reference_dir))

    text = tc.SEARCH_SENTENCES[1]
    w0 = tc.synth_cached(text, base)
    s0 = _cos(sim.embed_wav_array(w0, tc.SR), target)
    n0 = tc.naturalness_penalty(w0, text)
    # typical per-dim scale so both halves are perturbed at matched energy
    scale1 = float(base[:, 0, tc.TIMBRE].std())
    scale2 = float(base[:, 0, tc.PROSODY].std())
    print(f"base similarity={s0:.4f} naturalness_pen={n0:.4f}")
    print(f"per-dim std: timbre(0:128)={scale1:.4f} prosody(128:256)={scale2:.4f}\n")

    rng = np.random.default_rng(0)
    for mag in [float(m) for m in args.mags.split(",")]:
        for half, name, sc in ((tc.TIMBRE, "TIMBRE[0:128]", scale1),
                               (tc.PROSODY, "PROSODY[128:256]", scale2)):
            ds, dn = [], []
            for _ in range(args.trials):
                cand = base.clone()
                noise = torch.from_numpy(
                    rng.standard_normal(cand[:, :, half].shape).astype("float32"))
                cand[:, :, half] = cand[:, :, half] + mag * sc * noise
                w = synth.synthesize(text, cand)
                ds.append(_cos(sim.embed_wav_array(w, tc.SR), target) - s0)
                dn.append(tc.naturalness_penalty(w, text) - n0)
            print(f"mag={mag:<5} {name:16s} "
                  f"d_sim={np.mean(ds):+.4f}  d_natpen={np.mean(dn):+.4f}")
    print("\nRead: the half with large |d_sim| drives TIMBRE (search it); the "
          "half with large +d_natpen drives PROSODY/intelligibility (anchor it).")


if __name__ == "__main__":
    main()
