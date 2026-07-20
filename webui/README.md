# Kokoro VoiceClone — Live Studio (web UI)

A modern, animated showcase for the Kokoro-82M voice-cloning result.
It synthesizes speech **in the evaluator's browser** (Kokoro-82M compiled to
WebAssembly via [kokoro-js](https://www.npmjs.com/package/kokoro-js) /
Transformers.js) using **our searched `voice.pt` style tensor** — no server,
no backend, deploys as a static site on Vercel.

## What it shows
- **Live Voice Studio** — type any sentence, hear it in the cloned voice (or the
  blend / baseline), fully client-side.
- **A/B/C listening** — real target clips vs baseline stock voice vs our clone on
  held-out sentences, with the verified Resemblyzer cosine scores.
- **Research story** — animated: the 54-voice ranking, the 128-dim timbre/prosody
  split, the blend weights, the CMA-ES convergence curve, and the plateau/ceiling
  analysis.

## How the cloned voice runs in-browser
kokoro-js resolves a voice to a flat `float32[510*256]` blob and slices one 256-d
row per utterance into the model's `style` input. We export `voice.pt`
(`[510,1,256]`) to exactly that format (`public/voices/target_clone.bin`) and
override `generate_from_ids` to inject it (using `voice:"af_heart"` for the
en-us phonemization our tensor was built with). See `lib/kokoro.ts`.

## Regenerate assets (only if the tensors/metrics change)
The original repo is never modified; this reads it and writes into `public/`:
```bash
# from the repo's starter/ dir, with the project venv (torch+kokoro):
cd ../starter && ../.venv/bin/python ../webui/scripts/prep_assets.py
```

## Run locally
```bash
npm install
npm run dev        # http://localhost:3000
# or a production build:
npm run build && npm run start
```

## Deploy to Vercel
1. Push this `webui/` folder to a Git repo (or `vercel` CLI from here).
2. On vercel.com → New Project → import the repo → **Root Directory = `webui`**.
3. Framework preset auto-detects **Next.js**. Deploy. Done — it's fully static +
   client-side; the ~80 MB model is fetched once from the HuggingFace CDN in the
   browser and cached.

No environment variables required. First synthesis downloads the model (~80 MB,
q8); subsequent generations are instant.
