"""One-command reproduction of the whole pipeline.

    python run_all.py --reference_dir ../reference

Stages:
  A  rank.py         -> baseline (best single stock voice) + cached embeddings
  (probe_halves.py)  -> empirical timbre/prosody confirmation (optional, logged)
  B  blend_search.py -> best convex blend of top-K voices
  C  search.py       -> structured timbre refinement -> ../voice.pt
  V  verify.py       -> held-out similarity vs baseline

Everything is CPU, offline, Kokoro frozen, Resemblyzer-only.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(mod, *a):
    print(f"\n===== {mod} {' '.join(a)} =====", flush=True)
    subprocess.run([PY, "-u", os.path.join(HERE, mod), *a], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", default="../reference")
    ap.add_argument("--skip_probe", action="store_true")
    args = ap.parse_args()
    rd = args.reference_dir

    run("rank.py", "--reference_dir", rd)
    if not args.skip_probe:
        run("probe_halves.py", "--reference_dir", rd)
    run("blend_search.py", "--reference_dir", rd, "--topk", "8",
        "--iters", "25", "--pop", "10", "--nsent", "2")
    run("search.py", "--reference_dir", rd,
        "--start", os.path.join(HERE, "artifacts", "best_blend.pt"),
        "--iters", "30", "--pop", "12", "--out", os.path.join(HERE, "..", "voice.pt"))
    run("verify.py", "--reference_dir", rd,
        "--voice", os.path.join(HERE, "..", "voice.pt"))
    print("\nDONE. Final tensor at ../voice.pt")


if __name__ == "__main__":
    main()
