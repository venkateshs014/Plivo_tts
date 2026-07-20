"""Fitness function — the heart of the assignment.

PS warning: a fitness that maximizes ONLY Resemblyzer cosine drifts into
degraded, raspy audio the embedding loves and ears hate. So fitness =
speaker-similarity (robust across sentences) + self-consistency reward -
DSP naturalness penalty - manifold-distance regularizer. Uses ONLY
Resemblyzer (allowed) + hand-written DSP. No ASR.

Everything returns "higher is better" for score(); the CMA-ES minimizes
-score().
"""
import numpy as np

import similarity as sim
import tts_common as tc


def _cos(a, b):
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9))


class Fitness:
    def __init__(self, target_emb, sentences=None, manifold=None,
                 lam_std=0.6, alpha_consist=0.15, beta_nat=1.0,
                 delta_manifold=0.05):
        """
        target_emb : normalized mean Resemblyzer embedding of the reference.
        manifold   : optional (mean_vec, basis) of stock-voice TIMBRE halves
                     for the on-manifold distance penalty; or a callable
                     dist(voice_tensor)->float.
        """
        self.target = target_emb
        self.sentences = sentences or tc.SEARCH_SENTENCES
        self.manifold = manifold
        self.lam_std = lam_std
        self.alpha_consist = alpha_consist
        self.beta_nat = beta_nat
        self.delta_manifold = delta_manifold

    def evaluate(self, voice, detail=False):
        wavs, embs, sims, pens = [], [], [], []
        for t in self.sentences:
            w = tc.synth_cached(t, voice)
            e = sim.embed_wav_array(w, tc.SR)
            wavs.append(w)
            embs.append(e)
            sims.append(_cos(e, self.target))
            pens.append(tc.naturalness_penalty(w, t))

        sims = np.array(sims)
        # Robust similarity: reward the MEAN but punish inconsistency across
        # sentences (a candidate must be similar on ALL lengths, not one).
        sim_term = float(sims.mean() - self.lam_std * sims.std())

        # Self-consistency: the candidate's OWN embeddings across its sentences
        # should agree (degraded audio has an unstable identity).
        if len(embs) > 1:
            pc = [_cos(embs[i], embs[j])
                  for i in range(len(embs)) for j in range(i + 1, len(embs))]
            consist = float(np.mean(pc))
        else:
            consist = 0.0

        nat_pen = float(np.mean(pens))

        man_pen = 0.0
        if self.manifold is not None:
            man_pen = self._manifold_penalty(voice)

        score = (sim_term
                 + self.alpha_consist * consist
                 - self.beta_nat * nat_pen
                 - self.delta_manifold * man_pen)

        if detail:
            return {
                "score": score, "sim_mean": float(sims.mean()),
                "sim_min": float(sims.min()), "sim_std": float(sims.std()),
                "consist": consist, "nat_pen": nat_pen, "man_pen": man_pen,
                "sims": sims.tolist(), "wavs": wavs,
            }
        return score

    def _manifold_penalty(self, voice):
        if callable(self.manifold):
            return float(self.manifold(voice))
        mean_vec, basis = self.manifold
        # mean TIMBRE-half vector of the candidate across rows
        import torch
        v = voice.detach().to(torch.float32).cpu().numpy()
        tv = v[:, 0, tc.TIMBRE].mean(axis=0)          # [128]
        d = tv - mean_vec
        # residual after projecting onto the stock-voice subspace = how far
        # off the real-voice manifold we drifted.
        proj = basis @ (basis.T @ d)
        resid = d - proj
        return float(np.dot(resid, resid))
