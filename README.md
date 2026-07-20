# Voice Cloning in Kokoro-82M

Find the style tensor that makes a frozen text-to-speech model sound like a target speaker.
No training, no gradients, and no changes to the model.
We only search the voice space.

On held-out sentences that were never used during the search, the cloned voice scores a Resemblyzer cosine of about 0.698 against the target, compared to 0.597 for the best stock voice.
That is roughly a 16.8 percent improvement over the baseline, with clean and intelligible audio.

There is also a live web app that runs the model in the browser, so anyone can type a sentence and hear it in the cloned voice, with no server.

## Live demo

> **Try it live:** https://plivo-cv8n6c20z-md23b028-9407s-projects.vercel.app

Type any sentence and hear it spoken in the cloned voice, entirely in your browser, with no backend.

![The web app front page](docs/front-page.png)

---

## How the problem is solved

The core idea is to treat voice cloning as a search over a 256-dimensional style vector, not as training.
The model never changes, and no gradients are used.
Here is the whole solution in six steps.

1. **Read the model, do not guess.**
   We opened the frozen model's own source and learned two facts that shape everything: each sentence uses exactly one row of the `[510, 256]` tensor, and the 256 dimensions split into a timbre half and a prosody half.
2. **Split the search.**
   We search only the timbre half to change who the voice sounds like, and we keep the prosody half fixed so the words stay intelligible and the word-error gate is never at risk.
3. **Start from real voices.**
   We rank all 54 stock voices, pick the best as a baseline, then search a weighted blend of the top few, which stays intelligible for free because every candidate is a genuine mix of real voices.
4. **Refine with a gradient-free optimizer.**
   Starting from the blend, a CMA-ES search moves the timbre along real voice-variation directions, applied as one coherent shift across all rows so the gain holds on sentences of any length.
5. **Guide it with a fitness that cannot be gamed.**
   The score rewards speaker similarity but also punishes raspiness and rewards robustness under noise and cropping, so the search never drifts into audio that fools the metric but sounds bad.
6. **Verify honestly and ship the winner.**
   Every candidate is judged on held-out sentences it never saw during the search, and only a genuine improvement is kept.

The result beats the best stock voice by about 16.8 percent on unseen sentences, keeps the audio clean, and runs live in the browser.

---

## Table of contents

1. The problem
2. Results at a glance
3. How the model actually works (verified, not assumed)
4. The approach, stage by stage
5. The fitness function
6. Why the similarity plateaus
7. The web app
8. Repository layout
9. How to reproduce everything
10. Rules we followed
11. Deliverables

---

## 1. The problem

Kokoro-82M is a small, frozen, CPU-real-time text-to-speech model.
Every voice it can speak in is nothing more than a small style tensor handed to the model at synthesis time.
The 54 stock voices are just 54 saved tensors of shape `[510, 1, 256]`.

We are given eight short reference clips of a target speaker, a female speaker with an Indian and Hindi accented English voice, plus their transcripts.
The task is to produce a single `voice.pt` of the same shape so that Kokoro speaking with that tensor sounds like the target.

The grading is hidden and has two parts.
First, speaker similarity, measured as the cosine similarity between our synthesized audio and held-out recordings of the target, using a speaker embedding model.
Second, an intelligibility gate, where the audio is transcribed by an automatic speech recognizer and disqualified if the word error rate goes above 25 percent.
The baseline to beat is the best single stock voice, scored the same way.

---

## 2. Results at a glance

All similarity numbers below are Resemblyzer cosine to the target.
The held-out figures use nine sentences that were never seen during any search, which is the closest honest proxy for the grader's protocol.

| Voice | Held-out mean | Worst sentence | Naturalness penalty |
| --- | --- | --- | --- |
| Baseline `hf_beta` (best stock voice) | 0.597 | 0.567 | 0.09 |
| Stage C `voice.pt` (structured search) | 0.673 | 0.646 | 0.00 |
| Stage D `voice.pt` (shipped) | 0.698 | 0.672 | 0.00 |

The shipped voice beats the baseline by about 16.8 percent on unseen sentences, and by an even larger margin on the hardest sentence.
The naturalness penalty stays at zero, which means no clipping, natural pacing, and no raspiness, so the intelligibility gate is comfortably safe.

For context, the real target clips only score about 0.936 cosine to their own average, and two clips of the same real speaker bottom out near 0.77.
That 0.77 is effectively the noise floor of the embedding model for a single speaker, so a synthetic voice at 0.70 is already close to the realistic ceiling.

---

## 3. How the model actually works (verified, not assumed)

Two facts drive every design decision.
Rather than assume them, we verified both directly in the installed `kokoro==0.9.4` source and then confirmed them with our own experiment.

**Each sentence uses exactly one row of the tensor.**
In `kokoro/pipeline.py`, the voice pack is indexed as `pack[len(ps) - 1]`, where `ps` is the phoneme string.
So a sentence with a given number of phonemes picks exactly one of the 510 rows.
This matters because a naive search that perturbs all 510 rows with independent noise will show a gain on the sentence it tested and then lose it on an unseen sentence that lands on a different row.

**The 256 dimensions do two different jobs.**
In `kokoro/model.py`, the style vector is split in half.
The first 128 dimensions, `ref_s[:, :128]`, feed the decoder, which produces the acoustic timbre.
The last 128 dimensions, `ref_s[:, 128:]`, feed the predictor, which controls duration, pitch, and prosody.

The consequence is simple and powerful.
To change who the voice sounds like, we search the first half.
To protect the words and keep the speech intelligible, we anchor the second half and leave it fixed.
We also apply any change as one coherent shift across all 510 rows, so the gain survives on sentences of any length.

We confirmed this empirically with a halves probe.
Perturbing the first half moved the similarity the most at almost no cost to naturalness, while perturbing the second half barely moved similarity and mostly hurt naturalness.

---

## 4. The approach, stage by stage

The search runs in four stages, each building on the last.
Every stage keeps the model frozen and uses only Resemblyzer plus hand-written signal processing.

**Stage A, rank the stock voices.**
We score all 54 stock voices against the target and keep the best single voice as the baseline.
The winner is `hf_beta`, a Hindi female voice, which confirms the target is female with an Indian accent.
One voice, `zm_yunxia`, ranks second on raw cosine but sounds degraded, a textbook example of the embedding liking audio that a human rejects.
Our robust fitness later drives its weight to zero on its own.

**Stage B, search convex blends.**
We take the top voices and search a set of weights that sum to one, so every candidate is a genuine mix of real voices.
Because the mix stays on the manifold of real voices, it stays intelligible for free.
The search settles on a blend of the clean Italian female `if_sara`, the Hindi female `hf_beta`, and a touch of `hm_omega`.
It effectively borrows the clarity of one voice while keeping the identity of another.

**Stage C, structured timbre search.**
Starting from the blend, we shift the timbre half of all rows by one coherent delta drawn from a whitened principal component subspace of the stock voices.
A gradient-free optimizer, CMA-ES, walks a modest distance along real voice-variation directions, extrapolating slightly past the pure blend toward the target.
The prosody half stays anchored, so intelligibility is preserved.

**Stage D, refinement with a stronger fitness.**
This stage came out of a broad research pass into how to push speaker similarity further under these exact constraints.
Two ideas raised the score.
First, we made the fitness an ensemble instead of a single number, which is explained in the next section.
Second, we ran the timbre search over a fuller principal component basis, capturing about 99 percent of the stock-voice variation, seeded so it can never drop below the previous best.
A final free-form nudge on the raw timbre half accepted nothing, which is independent evidence that we are already sitting at the realistic edge of what the model can express.
The Stage D voice won on the held-out set, so it was shipped, and the previous version was kept as a backup.

---

## 5. The fitness function

The problem statement warns that a fitness which maximizes only speaker similarity will drift into raspy audio that the embedding loves and the ear hates.
Our fitness is built to refuse that trade, and it uses only Resemblyzer and hand-written signal processing, never an automatic speech recognizer.

The score combines several terms.

- Clean cosine to the target, averaged over several sentences of different lengths, which is the primary term and matches the grader.
- An augmentation ensemble, where we also require the match to hold after mild noise and cropping, aggregated so that a candidate must stay close under perturbation.
- A per-clip match, where the candidate is compared to each of the eight reference clips, not only to their average.
- Self-consistency, where the candidate's own embeddings across its sentences must agree, since degraded audio has an unstable identity.
- A naturalness penalty from signal processing, covering spectral flatness and high-frequency energy for raspiness, clipping, silence, and seconds-per-character for pacing.
- A manifold term that keeps the candidate close to the space of real voices.

The augmentation and per-clip terms are the important additions from Stage D.
Scoring one clean render against a single embedding was quietly overfitting that embedding, so the audio could look better to the metric without actually sounding closer to the target.
Requiring the match to survive perturbation and to hold against every reference clip makes the gains honest and helps them generalize to sentences we never searched on, and to a grader that may use a different speaker model than we do.

---

## 6. Why the similarity plateaus

On the sentences we search, similarity reaches about 0.73, and on held-out sentences it settles near 0.70, after which further search stops moving.
This is a representational ceiling, not a search-budget ceiling.

Kokoro's speaker space is spanned by 54 real voices, and the embedding model perceives a fixed timbre.
A speaker's identity also lives in prosody, rhythm, and fine accent details that sit in the anchored prosody half and in the frozen acoustic model itself.
A single 256-dimensional vector driving a frozen model cannot render those details without breaking the words, and our naturalness and manifold terms correctly refuse to trade intelligibility for the last decimals of cosine.
The free-form polish in Stage D accepting no moves is direct evidence of this ceiling.

---

## 7. The web app

The folder `webui/` is a modern, animated web application that demonstrates the result.
It is a separate project that reads from the main repository but never modifies it.

The key idea is that it runs Kokoro-82M entirely in the browser.
The model is compiled to WebAssembly through kokoro-js and Transformers.js, and we inject our own `voice.pt` as the voice.
kokoro-js stores each voice as a flat array of 510 by 256 floats and slices one row per utterance into the model's style input, so we export `voice.pt` to exactly that format and override the voice loader to use it.
The phonemization uses the American English setting, which is the same setting our `voice.pt` was built with, so the browser output matches the Python output.

The app has four parts.

- A live voice studio, where you type any sentence and hear it in the cloned voice, the blend, or the baseline, with no server.
- An A and B listening section, where the real target clips sit next to the baseline and the clone on held-out sentences, each with its verified similarity score.
- A research story that animates the ranking, the timbre and prosody split, the blend weights, the search convergence, and the ceiling analysis.
- An honesty guardrail, since live typed audio is played but never given a fabricated score, because the similarity model has no in-browser build.

The app is deployed on Vercel as a static site.
The only setting that matters when importing the repository is to set the root directory to `webui`.
Vercel detects Next.js automatically, needs no environment variables, and the model is fetched once from the public model host and cached in the browser.

---

## 8. Repository layout

```
tts_handout/
  voice.pt              the final shipped voice tensor
  README.md             this file
  RUNLOG.md             a per-run log of every search, what changed, what we heard
  NOTES.md              a short summary of the fitness, the best result, and the plateau
  SUMMARY.html          a standalone visual summary of the research
  reference/            the eight target clips and their transcripts
  kokoro_assets/        model config and the 54 stock voice tensors
  starter/              all runnable code
    synth.py            text plus style tensor to waveform
    similarity.py       Resemblyzer speaker-similarity helpers
    tts_common.py       sentences, DSP proxies, augmentations, caching
    rank.py             Stage A, rank the stock voices
    probe_halves.py     the timbre and prosody experiment
    fitness.py          the base fitness function
    fitness_robust.py   the ensemble fitness used in Stage D
    blend_search.py     Stage B, convex blend search
    search.py           Stage C, structured timbre search
    search_v2.py        Stage D, refined search
    cma.py              a self-contained CMA-ES in numpy
    verify.py           held-out verification against the baseline
    compare_ext.py      the ship decision on the expanded held-out set
    run_all.py          one command that runs the whole pipeline
  webui/                the in-browser web application
```

The large model weight `kokoro_assets/kokoro-v1_0.pth` is not stored in git, because it exceeds the file size limit of the hosting service.
Copy it from the handout kit into `kokoro_assets/` before running the Python pipeline.
The web app does not need it, since it fetches the model in the browser.

---

## 9. How to reproduce everything

You need Python 3.10 to 3.12 and espeak-ng installed on your machine.

Set up the environment once.

```
cd starter
python setup_env.py
```

Run the whole pipeline, which ranks the voices, runs the searches, and verifies against the baseline.

```
python run_all.py --reference_dir ../reference
```

Run the Stage D refinement and decide whether to ship it.

```
python search_v2.py --reference_dir ../reference --start ../voice.pt --out ../voice_v2.pt
python compare_ext.py --reference_dir ../reference --voices ../voice.pt ../voice_v2.pt
```

Run the web app locally.

```
cd ../webui
npm install
npm run dev
```

If you change the voice or the metrics, regenerate the web app assets, which reads the main repo and writes only into `webui/public`.

```
cd ../starter
python ../webui/scripts/prep_assets.py
```

---

## 10. Rules we followed

- The model stays frozen, with no fine-tuning and no gradients.
- The only pretrained helper is Resemblyzer, so we never use an automatic speech recognizer, even to check ourselves.
- Everything runs on CPU and works offline, since all weights ship with the kit.
- The target speaker consented to this exercise, and the kit must not be used to clone anyone who has not.

---

## 11. Deliverables

- `voice.pt`, the final style tensor.
- The search code under `starter/`, all runnable.
- `RUNLOG.md`, the graded per-run log.
- `NOTES.md`, the short summary of the fitness, the best result, and the plateau.
- `SUMMARY.html`, a standalone visual summary.
- `webui/`, the in-browser demonstration, deployed on Vercel.
