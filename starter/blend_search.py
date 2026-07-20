"""Stage B — search convex combinations of the top-K stock voices.

Weights live on the simplex (softmax parameterization), so every candidate is
a convex blend of REAL voices => it stays on the voice manifold => it stays
intelligible. We optimize the weights with CMA-ES against the robust fitness.
This alone typically beats the best single stock voice.

    python blend_search.py --reference_dir ../reference --topk 8 --iters 40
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


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--pop", type=int, default=10)
    ap.add_argument("--nsent", type=int, default=2, help="sentences per eval (speed)")
    ap.add_argument("--out", default=os.path.join(ART, "best_blend.pt"))
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)

    target = np.load(os.path.join(ART, "target_emb.npy"))
    ranking = json.load(open(os.path.join(ART, "ranking.json")))["ranking"]
    names = [r["name"] for r in ranking[:args.topk]]
    voices = synth.stock_voices()
    stack = torch.stack([voices[n] for n in names])   # [K,510,1,256]
    print("blending top-K:", names)

    # cover the length range with few sentences: short + long
    sents = (tc.SEARCH_SENTENCES if args.nsent >= 3
             else [tc.SEARCH_SENTENCES[0], tc.SEARCH_SENTENCES[-1]])
    fit = Fitness(target, sentences=sents)

    def blend_from_z(z):
        w = softmax(z)
        return (torch.from_numpy(w.astype("float32"))[:, None, None, None]
                * stack).sum(0)

    def objective(z):
        return -fit.evaluate(blend_from_z(z))

    # start at the top voice (z favoring index 0)
    z0 = np.zeros(len(names))
    z0[0] = 1.0
    opt = CMAES(z0, sigma0=0.8, popsize=args.pop, seed=1, maxiter=args.iters)

    evals = 0
    while not opt.stop():
        Z = opt.ask()
        F = []
        for z in Z:
            F.append(objective(z))
            evals += 1
        opt.tell(Z, F)
        bx, bf = opt.best()
        print(f"gen {opt.iter:3d}  best_score={-bf:.4f}  sigma={opt.sigma:.3f}  "
              f"weights={np.round(softmax(bx),3).tolist()}")

    bx, bf = opt.best()
    best = blend_from_z(bx)
    torch.save(best, args.out)
    d = fit.evaluate(best, detail=True)
    weights = {n: float(w) for n, w in zip(names, softmax(bx))}
    json.dump({"names": names, "weights": weights, "detail":
               {k: v for k, v in d.items() if k != "wavs"}, "evals": evals},
              open(os.path.join(ART, "blend_result.json"), "w"), indent=2)
    print(f"\nBEST BLEND score={d['score']:.4f} sim_mean={d['sim_mean']:.4f} "
          f"sim_min={d['sim_min']:.4f} nat_pen={d['nat_pen']:.4f}")
    print("weights:", {n: round(w, 3) for n, w in weights.items() if w > 0.02})
    print(f"saved {args.out} + artifacts/blend_result.json ({evals} evals)")


if __name__ == "__main__":
    main()
