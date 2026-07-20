"""Shared utilities: sentence sets, DSP naturalness proxies (numpy-only,
no pretrained models), synthesis cache, and voice-tensor helpers.

Rules honored: the ONLY pretrained helper is Resemblyzer (used in
fitness.py). Everything here is hand-written signal processing — allowed.
"""
import hashlib
import os

import numpy as np
import torch

import synth
import similarity as sim

SR = synth.SR  # 24000

# ---- Sentence sets -------------------------------------------------------
# Varied lengths => varied phoneme counts => the synthesizer indexes DIFFERENT
# rows of the [510,1,256] voice pack (row = phoneme_count-1). Evaluating across
# lengths is how a search gain generalizes to the hidden, unseen sentences.
# We deliberately do NOT reuse the reference transcripts for the search, and
# keep a separate held-out set for honest final verification.
SEARCH_SENTENCES = [
    "Thanks for calling, how can I help you today?",                       # short
    "Could you please confirm the last four digits of your account?",       # medium
    "I really appreciate your patience while we sort this out for you.",     # long
]

HELDOUT_SENTENCES = [
    "Let me check that for you and get right back to you.",
    "The meeting has been moved to Thursday at four in the afternoon.",
    "Honestly, I did not expect the weather to change so quickly today.",
]

# A larger, independent evaluation set (never used in any search) for a
# lower-variance held-out comparison when deciding whether to ship a candidate.
HELDOUT_EXT = HELDOUT_SENTENCES + [
    "Can you hear me alright, or should I move somewhere quieter?",
    "The package was left with the neighbour on the second floor.",
    "I think we should double check the numbers before the call.",
    "It started raining just as we were about to leave the house.",
    "Please hold on for a moment while I pull up your details.",
    "That sounds good to me, let us go ahead and book it.",
]


# ---- Voice-tensor helpers ------------------------------------------------
TIMBRE = slice(0, 128)     # ref_s[:, :128] -> decoder -> acoustic TIMBRE
PROSODY = slice(128, 256)  # ref_s[:, 128:] -> predictor -> duration/F0/energy


def voice_hash(v):
    if isinstance(v, torch.Tensor):
        b = v.detach().to(torch.float32).cpu().numpy().tobytes()
    else:
        b = np.asarray(v, dtype=np.float32).tobytes()
    return hashlib.blake2b(b, digest_size=16).hexdigest()


# ---- Synthesis cache -----------------------------------------------------
# Candidates change every eval so cross-candidate reuse is limited, but caching
# still saves the repeated held-out / listening re-synths and stock-voice work.
_SYNTH_CACHE = {}


def synth_cached(text, voice):
    key = (text, voice_hash(voice))
    w = _SYNTH_CACHE.get(key)
    if w is None:
        w = synth.synthesize(text, voice)
        _SYNTH_CACHE[key] = w
    return w


def cache_size():
    return len(_SYNTH_CACHE)


# ---- DSP naturalness / intelligibility proxies (no ASR, no models) -------
def _frames(x, win=1024, hop=512):
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx] * np.hanning(win)[None, :]


def clipping_ratio(x):
    return float(np.mean(np.abs(x) > 0.99))


def rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def spectral_flatness(x):
    """Geometric/arithmetic mean of the power spectrum. High for noisy /
    raspy / buzzy audio, low for clean voiced speech. A classic tonality
    measure — the single best cheap raspiness detector we have without a model."""
    F = np.abs(np.fft.rfft(_frames(x), axis=1)) ** 2 + 1e-10
    gm = np.exp(np.mean(np.log(F), axis=1))
    am = np.mean(F, axis=1)
    return float(np.mean(gm / am))


def hf_energy_ratio(x, sr=SR, cutoff=6000):
    """Fraction of spectral energy above `cutoff` Hz. Synthesis artifacts and
    raspiness pile up in the high band; natural speech is bottom-heavy."""
    F = np.abs(np.fft.rfft(_frames(x), axis=1)) ** 2
    freqs = np.fft.rfftfreq(F.shape[1] * 2 - 2, 1 / sr) if False else \
        np.linspace(0, sr / 2, F.shape[1])
    hi = F[:, freqs >= cutoff].sum()
    tot = F.sum() + 1e-10
    return float(hi / tot)


def silence_ratio(x, win=1024, hop=512):
    fr = _frames(x, win, hop)
    e = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    thr = 0.05 * (e.max() + 1e-9)
    return float(np.mean(e < thr))


def duration_per_char(x, text, sr=SR):
    """Seconds of audio per character. Natural English TTS lands ~0.05-0.09
    s/char. Way low => words dropped/mangled (WER risk); way high => smeared /
    stuttering. A cheap, model-free intelligibility proxy."""
    nchar = max(1, len([c for c in text if c.isalpha()]))
    return float(len(x) / sr / nchar)


def naturalness_report(x, text):
    return {
        "clip": clipping_ratio(x),
        "flat": spectral_flatness(x),
        "hf": hf_energy_ratio(x),
        "sil": silence_ratio(x),
        "spc": duration_per_char(x, text),
        "rms": rms(x),
        "dur": len(x) / SR,
    }


def naturalness_penalty(x, text):
    """A single non-negative penalty; 0 = clean/plausible. Tuned so a healthy
    stock voice scores near 0 and degraded audio scores clearly positive."""
    r = naturalness_report(x, text)
    p = 0.0
    p += 8.0 * r["clip"]                                  # any clipping is bad
    p += 2.0 * max(0.0, r["flat"] - 0.18)                # raspiness / buzz
    p += 3.0 * max(0.0, r["hf"] - 0.14)                  # excess high-freq junk
    p += 1.5 * max(0.0, r["sil"] - 0.55)                 # too much dead air
    # duration plausibility: penalize outside [0.045, 0.11] s/char
    if r["spc"] < 0.045:
        p += 6.0 * (0.045 - r["spc"])
    elif r["spc"] > 0.11:
        p += 4.0 * (r["spc"] - 0.11)
    # near-silent / dead output
    if r["rms"] < 0.01:
        p += 2.0
    return float(p)


# ---- Augmentations for the robustness-ensemble fitness -------------------
# A candidate that stays close to the target under mild acoustic perturbations
# is matching the SPEAKER, not a quirk of one clean render (research Tactic 2:
# a single-encoder cosine overfits; require robustness). Resemblyzer's
# preprocess_wav loudness-normalizes, so gain augmentation is a no-op and is
# omitted; we perturb with noise and temporal crops instead.
def aug_noise(wav, snr_db=25.0, rng=None):
    rng = rng or np.random
    sig = np.mean(wav ** 2) + 1e-9
    npow = sig / (10 ** (snr_db / 10))
    return (wav + rng.standard_normal(len(wav)).astype("float32") * np.sqrt(npow)).astype("float32")


def aug_crop(wav, frac=0.7, tail=False):
    n = int(len(wav) * frac)
    if n < 1:
        return wav
    return wav[-n:] if tail else wav[:n]


def augmentations(wav, rng=None):
    """Return the clean wav plus mild perturbed versions (research Tactic 2)."""
    return [
        wav,
        aug_noise(wav, 25.0, rng),
        aug_crop(wav, 0.7, tail=False),
        aug_crop(wav, 0.7, tail=True),
    ]
