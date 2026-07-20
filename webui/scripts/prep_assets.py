"""Prepare all static assets for the web UI. READS the original repo
(read-only) and WRITES only into webui/public/. Never modifies the repo.

Run from the repo's `starter/` dir with the project venv (has torch+kokoro):
    cd starter && ../.venv/bin/python ../webui/scripts/prep_assets.py

Produces:
  webui/public/voices/*.bin      final/baseline/blend style tensors as flat
                                 float32[510*256] (the format kokoro.js expects)
  webui/public/audio/reference/  the 8 real target clips (copied)
  webui/public/audio/ab/         held-out sentences rendered w/ baseline & final
  webui/public/audio/demo/       demo-bank sentences rendered w/ the clone (fallback)
  webui/public/data/metrics.json all numbers the UI displays
"""
import glob
import json
import os
import shutil
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "starter"))  # make synth/similarity importable
os.environ.setdefault("KOKORO_DIR", os.path.join(REPO, "kokoro_assets"))

import synth              # noqa: E402
import similarity as sim  # noqa: E402
import tts_common as tc   # noqa: E402
ART = os.path.join(REPO, "starter", "artifacts")
PUB = os.path.abspath(os.path.join(HERE, "..", "public"))


def export_bin(voice_path, out_name):
    """[510,1,256] torch -> flat float32[510*256] little-endian .bin"""
    v = synth.load_voice(voice_path)                # [510,1,256] float32
    flat = v[:, 0, :].contiguous().numpy().astype("<f4").ravel()
    assert flat.size == 510 * 256, flat.size
    flat.tofile(os.path.join(PUB, "voices", out_name))
    return v


def render(voice, text, out):
    import soundfile as sf
    sf.write(out, synth.synthesize(text, voice), tc.SR)


def main():
    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(PUB, exist_ok=True)

    # 1) style tensors -> .bin (final clone, baseline, blend)
    final = export_bin(os.path.join(REPO, "voice.pt"), "target_clone.bin")
    base = export_bin(os.path.join(ART, "baseline_best.pt"), "baseline_hfbeta.bin")
    blend = export_bin(os.path.join(ART, "best_blend.pt"), "blend.bin")
    print("exported voices/*.bin")

    # 2) copy the 8 real reference clips
    for f in sorted(glob.glob(os.path.join(REPO, "reference", "*.wav"))):
        shutil.copy(f, os.path.join(PUB, "audio", "reference", os.path.basename(f)))
    print("copied reference clips")

    # 3) A/B held-out renders (baseline vs final) on the held-out sentences
    target = np.load(os.path.join(ART, "target_emb.npy"))
    ab = []
    for i, t in enumerate(tc.HELDOUT_SENTENCES):
        row = {"idx": i, "text": t}
        for tag, v in (("baseline", base), ("final", final)):
            p = os.path.join(PUB, "audio", "ab", f"s{i}_{tag}.wav")
            render(v, t, p)
            w, _ = __import__("soundfile").read(p, dtype="float32")
            row[tag + "_sim"] = float(sim.similarity_to_target(w, target))
        ab.append(row)
    print("rendered A/B held-out clips")

    # 4) demo-bank: clone renders of common sentences (fallback if WASM slow)
    demo_sentences = [
        "Hi there, thanks for waiting. How can I help you today?",
        "Your order has been confirmed and will arrive on Saturday morning.",
        "Could you please read out the last four digits of your reference number?",
        "I grew up in a small town, but I have lived in the city for years now.",
        "Let me check that for you and get right back to you.",
        "Honestly, the best part of the trip was the food.",
        "We can reschedule your appointment to Tuesday afternoon if that works.",
        "Thank you so much for your help today, I really appreciate it.",
    ]
    demo = []
    for i, t in enumerate(demo_sentences):
        p = os.path.join(PUB, "audio", "demo", f"demo{i}.wav")
        render(final, t, p)
        demo.append({"idx": i, "text": t, "file": f"audio/demo/demo{i}.wav"})
    print("rendered demo bank")

    # 5) metrics JSON (verified numbers from our runs)
    ranking = json.load(open(os.path.join(ART, "ranking.json")))["ranking"]
    blend_res = json.load(open(os.path.join(ART, "blend_result.json")))
    search_res = json.load(open(os.path.join(ART, "search_result.json")))

    # Resemblyzer ceiling from the real target clips
    embs = np.stack([sim.embed_file(f) for f in sorted(
        glob.glob(os.path.join(REPO, "reference", "*.wav")))])
    m = embs.mean(0); m /= np.linalg.norm(m)
    cos = lambda a, b: float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    selfsim = [cos(e, m) for e in embs]
    pw = [cos(embs[i], embs[j]) for i in range(len(embs)) for j in range(i + 1, len(embs))]

    # canonical held-out numbers computed dynamically on the expanded set
    def heldout(voice):
        s = np.array([sim.similarity_to_target(synth.synthesize(t, voice), target)
                      for t in tc.HELDOUT_EXT])
        return float(s.mean()), float(s.min())
    b_mean, b_min = heldout(base)
    f_mean, f_min = heldout(final)

    metrics = {
        "baseline": {"name": "hf_beta", "search_sim": 0.6126,
                     "heldout_sim": round(b_mean, 4), "heldout_min": round(b_min, 4)},
        "final": {"search_sim": round(search_res["detail"]["sim_mean"], 4),
                  "search_min": round(search_res["detail"]["sim_min"], 4),
                  "heldout_sim": round(f_mean, 4), "heldout_min": round(f_min, 4),
                  "nat_pen": 0.0},
        "improvement_pct": round(100 * (f_mean - b_mean) / b_mean, 1),
        "ranking": [{"name": r["name"], "sim": round(r["sim_mean"], 4),
                     "nat": round(r["nat_pen"], 3)} for r in ranking[:12]],
        "blend": {"weights": {k: round(v, 3) for k, v in blend_res["weights"].items()
                              if v > 0.02},
                  "sim_mean": round(blend_res["detail"]["sim_mean"], 4)},
        "convergence": [round(x, 4) for x in search_res.get("hist", [])],
        "pca_cumvar": round(search_res.get("cumvar", 0.906), 3),
        "ceiling": {"self_sim_mean": round(float(np.mean(selfsim)), 4),
                    "self_sim_min": round(float(np.min(selfsim)), 4),
                    "intra_pairwise_mean": round(float(np.mean(pw)), 4),
                    "intra_pairwise_min": round(float(np.min(pw)), 4)},
        "ab": ab,
        "demo": demo,
        "reference_clips": [f"audio/reference/{os.path.basename(f)}" for f in
                            sorted(glob.glob(os.path.join(PUB, "audio", "reference", "*.wav")))],
    }
    json.dump(metrics, open(os.path.join(PUB, "data", "metrics.json"), "w"), indent=2)
    print("wrote data/metrics.json")
    print("\nDONE. Assets in", PUB)


if __name__ == "__main__":
    main()
