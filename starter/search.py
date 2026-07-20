"""Stage C — structured perturbation search (rewrite of the naive skeleton).

What the skeleton got wrong and we fix:
  * fitness beyond raw similarity            -> fitness.Fitness (DSP + consistency)
  * one sentence overfits                    -> evaluate on 3 varied-length sentences
  * randn_like perturbs all 510 rows freely  -> we shift the TIMBRE half of ALL
      rows by ONE coherent delta (generalizes to unseen sentence lengths/rows)
  * all 256 dims treated alike               -> we move ONLY the timbre half
      (dims 0:128, decoder) and ANCHOR the prosody half (128:256, predictor)
      so intelligibility / duration is preserved (WER gate stays safe)
  * unstructured, drifts off-manifold        -> we search in a PCA subspace of
      the 54 stock voices' timbre halves (low-dim, realistic) + CMA-ES

    python search.py --reference_dir ../reference --start artifacts/best_blend.pt \
        --iters 30 --out voice.pt
"""
import argparse
import json
import os

import numpy as np
import torch

import synth
import similarity as sim
import tts_common as tc
from fitness import Fitness
from cma import CMAES

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


def build_timbre_pca(voices, k=24):
    """PCA over the per-voice MEAN timbre vector (mean across rows). Returns a
    whitened basis so coefficient magnitude ~1 == one std of real-voice
    variation along that axis (keeps candidates on the real-voice manifold)."""
    M = np.stack([v[:, 0, tc.TIMBRE].mean(axis=0).numpy() for v in voices.values()])
    mean = M.mean(axis=0)
    Xc = M - mean
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(k, Vt.shape[0])
    comps = Vt[:k]                             # [k,128] orthonormal
    stds = S[:k] / np.sqrt(len(voices) - 1)    # spread along each axis
    whitened = comps * stds[:, None]           # [k,128], coeff*this = delta
    var = (S ** 2).cumsum() / (S ** 2).sum()
    return mean.astype("float32"), whitened.astype("float32"), float(var[k - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--start", default=os.path.join(ART, "best_blend.pt"))
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--k", type=int, default=20)
    # sigma is per-axis in whitened units; typical step ||c|| ~ sigma*sqrt(k).
    # Keep steps small so we make LOCAL timbre adjustments near the blend
    # rather than jumping off into degraded audio.
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--coeff_pen", type=float, default=0.01)
    ap.add_argument("--listen_every", type=int, default=6)
    ap.add_argument("--out", default="voice.pt")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(ART, exist_ok=True)

    target = np.load(os.path.join(ART, "target_emb.npy"))
    start = args.start if os.path.exists(args.start) else os.path.join(
        ART, "baseline_best.pt")
    base = synth.load_voice(start)
    print(f"start tensor: {start}  shape={tuple(base.shape)}")

    voices = synth.stock_voices()
    mean, whitened, cumvar = build_timbre_pca(voices, k=args.k)
    print(f"timbre PCA: k={whitened.shape[0]} dims, cum.var={cumvar:.3f}")
    W = torch.from_numpy(whitened)             # [k,128]

    fit = Fitness(target, sentences=tc.SEARCH_SENTENCES)

    def voice_from_c(c):
        # coherent timbre delta broadcast to ALL 510 rows; prosody untouched
        delta = torch.from_numpy((c.astype("float32")[None, :] @ whitened)[0])  # [128]
        cand = base.clone()
        cand[:, 0, tc.TIMBRE] = cand[:, 0, tc.TIMBRE] + delta[None, :]
        return cand

    listen_dir = os.path.join(ART, "listen")
    os.makedirs(listen_dir, exist_ok=True)
    import soundfile as sf

    hist = []

    def objective(c):
        s = fit.evaluate(voice_from_c(c))
        s -= args.coeff_pen * float(np.dot(c, c))   # stay near the manifold cloud
        return -s

    base_score = fit.evaluate(base, detail=True)
    print(f"start fitness score={base_score['score']:.4f} "
          f"sim_mean={base_score['sim_mean']:.4f} sim_min={base_score['sim_min']:.4f}")

    c0 = np.zeros(whitened.shape[0])
    opt = CMAES(c0, sigma0=args.sigma, popsize=args.pop, seed=2,
                maxiter=args.iters, bounds=(np.full_like(c0, -2.5),
                                            np.full_like(c0, 2.5)))
    # Seed best with the START (c=0 == the blend) so the search can NEVER
    # return something worse than what Stage B handed us. We only move if a
    # candidate beats the blend after paying the small coeff penalty.
    opt.best_x = c0.copy()
    opt.best_f = objective(c0)
    evals = 1
    while not opt.stop():
        C = opt.ask()
        F = [objective(c) for c in C]
        evals += len(C)
        opt.tell(C, F)
        bx, bf = opt.best()
        hist.append(-bf)
        print(f"gen {opt.iter:3d}  best_score={-bf:.4f}  sigma={opt.sigma:.3f}  "
              f"||c||={np.linalg.norm(bx):.2f}")
        if opt.iter % args.listen_every == 0:
            d = fit.evaluate(voice_from_c(bx), detail=True)
            sf.write(os.path.join(listen_dir, f"gen{opt.iter:03d}.wav"),
                     d["wavs"][2], tc.SR)

    bx, bf = opt.best()
    best = voice_from_c(bx)
    torch.save(best, args.out)
    d = fit.evaluate(best, detail=True)
    for i, w in enumerate(d["wavs"]):
        sf.write(os.path.join(listen_dir, f"final_s{i}.wav"), w, tc.SR)
    json.dump({"start": start, "evals": evals, "coeffs": bx.tolist(),
               "cumvar": cumvar, "hist": hist,
               "detail": {k: v for k, v in d.items() if k != "wavs"}},
              open(os.path.join(ART, "search_result.json"), "w"), indent=2)
    print(f"\nFINAL score={d['score']:.4f} sim_mean={d['sim_mean']:.4f} "
          f"sim_min={d['sim_min']:.4f} nat_pen={d['nat_pen']:.4f} -> saved {args.out}")
    print(f"wrote {listen_dir}/final_s*.wav — LISTEN before submitting ({evals} evals)")


if __name__ == "__main__":
    main()
