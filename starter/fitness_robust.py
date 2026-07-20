"""Robustness-ensemble fitness (research Tactics 2 & 5).

Optimizing a single clean Resemblyzer cosine overfits the proxy and can drift
from the hidden ground-truth verifier (verified finding: proxy cosine can hit
0.9+ while true similarity is ~0.3). We therefore keep the CLEAN cosine as the
primary term (it matches the grader) but ADD:
  * an augmentation ensemble (noise + temporal crops) aggregated as mean - std,
    so a candidate must stay close to the target under mild perturbations;
  * a per-reference-clip match (mean cosine to each of the 8 target clips, not
    only their centroid) for a more robust target estimate;
  * self-consistency across the candidate's own sentences;
  * the same DSP naturalness penalty (WER protection).

Still Resemblyzer-only + hand DSP. No ASR, model frozen.
"""
import numpy as np

import similarity as sim
import tts_common as tc


def _cos(a, b):
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))


class RobustFitness:
    def __init__(self, target_mean, clip_embs, sentences=None,
                 w_clean=1.0, w_aug=0.3, w_clip=0.15, w_consist=0.1,
                 beta_nat=1.0, lam_aug=0.5, seed=0):
        self.target = target_mean                 # normalized mean embedding
        self.clips = clip_embs                     # [N,256] per-clip embeddings
        self.sentences = sentences or tc.SEARCH_SENTENCES
        self.w_clean, self.w_aug = w_clean, w_aug
        self.w_clip, self.w_consist = w_clip, w_consist
        self.beta_nat, self.lam_aug = beta_nat, lam_aug
        self.rng = np.random.default_rng(seed)

    def evaluate(self, voice, detail=False):
        clean_sims, aug_sims, clip_sims, clean_embs, pens = [], [], [], [], []
        for t in self.sentences:
            wav = tc.synth_cached(t, voice)
            pens.append(tc.naturalness_penalty(wav, t))
            augs = tc.augmentations(wav, self.rng)
            embs = [sim.embed_wav_array(a, tc.SR) for a in augs]
            clean_embs.append(embs[0])
            clean_sims.append(_cos(embs[0], self.target))
            aug_sims.extend(_cos(e, self.target) for e in embs[1:])
            clip_sims.append(np.mean([_cos(embs[0], c) for c in self.clips]))

        clean = float(np.mean(clean_sims))                       # matches grader
        aug = float(np.mean(aug_sims) - self.lam_aug * np.std(aug_sims))
        clip = float(np.mean(clip_sims))
        if len(clean_embs) > 1:
            pc = [_cos(clean_embs[i], clean_embs[j])
                  for i in range(len(clean_embs)) for j in range(i + 1, len(clean_embs))]
            consist = float(np.mean(pc))
        else:
            consist = 0.0
        nat = float(np.mean(pens))

        score = (self.w_clean * clean + self.w_aug * aug + self.w_clip * clip
                 + self.w_consist * consist - self.beta_nat * nat)

        if detail:
            return {"score": score, "clean": clean, "aug": aug, "clip": clip,
                    "consist": consist, "nat_pen": nat,
                    "clean_sims": clean_sims}
        return score
