"""Honest final verification: score a candidate tensor against the target on
HELD-OUT sentences that were NEVER used during the search, next to the
baseline. This is the closest we can get to the graders' protocol (their
unseen sentences), using the allowed Resemblyzer helper only.

    python verify.py --reference_dir ../reference --voice ../voice.pt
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


def score(voice, target, sentences, dump=None):
    sims, reps = [], []
    for i, t in enumerate(sentences):
        w = synth.synthesize(t, voice)
        sims.append(_cos(sim.embed_wav_array(w, tc.SR), target))
        reps.append(tc.naturalness_report(w, t))
        if dump:
            import soundfile as sf
            os.makedirs(dump, exist_ok=True)
            sf.write(os.path.join(dump, f"heldout_s{i}.wav"), w, tc.SR)
    sims = np.array(sims)
    return sims, reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--voice", required=True)
    ap.add_argument("--baseline", default=os.path.join(ART, "baseline_best.pt"))
    ap.add_argument("--dump", default=os.path.join(ART, "heldout"))
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)

    target = (np.load(os.path.join(ART, "target_emb.npy"))
              if os.path.exists(os.path.join(ART, "target_emb.npy"))
              else sim.target_embedding(args.reference_dir))
    sents = tc.HELDOUT_SENTENCES

    cand = synth.load_voice(args.voice)
    assert tuple(cand.shape) == (510, 1, 256), f"bad shape {tuple(cand.shape)}"
    cs, cr = score(cand, target, sents, dump=args.dump)
    print(f"CANDIDATE {args.voice}")
    print(f"  held-out sim: mean={cs.mean():.4f} min={cs.min():.4f} per={np.round(cs,4).tolist()}")
    for i, r in enumerate(cr):
        print(f"    s{i}: clip={r['clip']:.3f} flat={r['flat']:.3f} hf={r['hf']:.3f} "
              f"spc={r['spc']:.3f} dur={r['dur']:.2f}")

    if os.path.exists(args.baseline):
        base = synth.load_voice(args.baseline)
        bs, _ = score(base, target, sents)
        print(f"\nBASELINE {args.baseline}")
        print(f"  held-out sim: mean={bs.mean():.4f} min={bs.min():.4f} per={np.round(bs,4).tolist()}")
        print(f"\nIMPROVEMENT over baseline: mean {cs.mean()-bs.mean():+.4f} "
              f"({100*(cs.mean()-bs.mean())/abs(bs.mean()):+.1f}%)  "
              f"min {cs.min()-bs.min():+.4f}")


if __name__ == "__main__":
    main()
