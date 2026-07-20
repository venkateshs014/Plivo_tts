"""Stage D — refine the shipped voice.pt further (research Tactics 2 & 3).

Two phases, both on the TIMBRE half only (prosody anchored => WER safe), both
scored by the robustness-ensemble fitness, both seeded so they can never
regress below the start:
  Phase 1  full-rank stock PCA subspace, CMA-ES (re-derived basis, more dims
           than Stage C) starting from the current voice.pt.
  Phase 2  a small FREE 128-dim timbre delta, annealed (1+lambda)-ES, strongly
           regularized toward the manifold — lets the timbre extrapolate a
           little past the 54-voice hull toward the target.

Held-out sentences are NEVER touched here; the ship decision is made
separately by verify.py on tts_common.HELDOUT_EXT.

    python search_v2.py --reference_dir ../reference --start ../voice.pt --out ../voice_v2.pt
"""
import argparse
import json
import os

import numpy as np
import torch

import synth
import similarity as sim
import tts_common as tc
from fitness_robust import RobustFitness
from search import build_timbre_pca
from cma import CMAES

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


def clip_embeddings(reference_dir):
    import glob
    fs = sorted(glob.glob(os.path.join(reference_dir, "*.wav")))
    return np.stack([sim.embed_file(f) for f in fs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--start", default="../voice.pt")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--p1_pop", type=int, default=12)
    ap.add_argument("--p1_iters", type=int, default=22)
    ap.add_argument("--p1_sigma", type=float, default=0.12)
    ap.add_argument("--p2_evals", type=int, default=160)
    ap.add_argument("--p2_sigma", type=float, default=0.015)
    ap.add_argument("--p2_manifold", type=float, default=6.0)
    ap.add_argument("--out", default="../voice_v2.pt")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)

    target = np.load(os.path.join(ART, "target_emb.npy"))
    clips = clip_embeddings(args.reference_dir)
    base = synth.load_voice(args.start).clone()
    sents = [tc.SEARCH_SENTENCES[0], tc.SEARCH_SENTENCES[2]]  # short + long
    fit = RobustFitness(target, clips, sentences=sents)

    d0 = fit.evaluate(base, detail=True)
    print(f"START robust score={d0['score']:.4f} clean={d0['clean']:.4f} "
          f"aug={d0['aug']:.4f} clip={d0['clip']:.4f} nat={d0['nat_pen']:.4f}")

    # ---- Phase 1: stock-PCA subspace CMA-ES (coherent timbre delta) ----
    voices = synth.stock_voices()
    _, whitened, cumvar = build_timbre_pca(voices, k=args.k)
    print(f"Phase 1 PCA: k={whitened.shape[0]} cum.var={cumvar:.3f}")

    def voice_from_c(c):
        delta = torch.from_numpy((c.astype("float32")[None, :] @ whitened)[0])
        cand = base.clone()
        cand[:, 0, tc.TIMBRE] = cand[:, 0, tc.TIMBRE] + delta[None, :]
        return cand

    c0 = np.zeros(whitened.shape[0])
    opt = CMAES(c0, sigma0=args.p1_sigma, popsize=args.p1_pop, seed=7,
                maxiter=args.p1_iters, bounds=(np.full_like(c0, -2.5), np.full_like(c0, 2.5)))
    opt.best_x, opt.best_f = c0.copy(), -(fit.evaluate(base) - 0.0)
    evals = 1
    while not opt.stop():
        C = opt.ask()
        F = [-(fit.evaluate(voice_from_c(c)) - 0.01 * float(np.dot(c, c))) for c in C]
        evals += len(C)
        opt.tell(C, F)
        bx, bf = opt.best()
        print(f"  P1 gen {opt.iter:3d} score={-bf:.4f} sigma={opt.sigma:.3f} ||c||={np.linalg.norm(bx):.2f}")
    p1 = voice_from_c(opt.best()[0])
    d1 = fit.evaluate(p1, detail=True)
    print(f"Phase 1 done score={d1['score']:.4f} clean={d1['clean']:.4f} ({evals} evals)")

    # ---- Phase 2: free 128-dim timbre delta, annealed (1+lambda)-ES ----
    stock_std = float(np.stack([v[:, 0, tc.TIMBRE].numpy() for v in voices.values()]).std())
    rng = np.random.default_rng(11)
    best = p1.clone()
    best_f = fit.evaluate(best)
    delta = np.zeros(128, dtype="float32")
    sigma = args.p2_sigma
    LAMB = 6
    p2_evals = 0
    accepted = 0
    while p2_evals < args.p2_evals:
        improved = False
        for _ in range(LAMB):
            step = rng.standard_normal(128).astype("float32") * sigma * stock_std
            nd = delta + step
            cand = p1.clone()
            cand[:, 0, tc.TIMBRE] = cand[:, 0, tc.TIMBRE] + torch.from_numpy(nd)[None, :]
            man = args.p2_manifold * float(np.dot(nd, nd) / (stock_std ** 2))
            f = fit.evaluate(cand) - man
            p2_evals += 1
            if f > best_f:
                best_f, delta, best, improved, accepted = f, nd, cand, True, accepted + 1
        sigma *= 1.08 if improved else 0.9
        sigma = float(np.clip(sigma, 0.003, 0.05))
        if p2_evals % 24 == 0:
            print(f"  P2 evals {p2_evals:3d} score={fit.evaluate(best):.4f} sigma={sigma:.4f} acc={accepted} ||d||/std={np.linalg.norm(delta)/stock_std:.2f}")

    d2 = fit.evaluate(best, detail=True)
    torch.save(best, args.out)
    import soundfile as sf
    os.makedirs(os.path.join(ART, "listen"), exist_ok=True)
    sf.write(os.path.join(ART, "listen", "v2_final.wav"),
             synth.synthesize(tc.SEARCH_SENTENCES[2], best), tc.SR)
    json.dump({"start": args.start, "start_detail": d0, "p1_detail": d1,
               "final_detail": d2, "k": args.k, "cumvar": cumvar,
               "p2_delta_norm_over_std": float(np.linalg.norm(delta) / stock_std)},
              open(os.path.join(ART, "search_v2_result.json"), "w"), indent=2)
    print(f"\nFINAL v2 score={d2['score']:.4f} clean={d2['clean']:.4f} "
          f"aug={d2['aug']:.4f} clip={d2['clip']:.4f} nat={d2['nat_pen']:.4f} -> {args.out}")
    print("Now run verify.py on HELDOUT_EXT to decide whether to ship.")


if __name__ == "__main__":
    main()
