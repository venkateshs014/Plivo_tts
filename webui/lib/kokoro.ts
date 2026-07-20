"use client";
/**
 * In-browser Kokoro-82M synthesis with OUR cloned voice tensor.
 *
 * kokoro-js resolves a voice name to a flat float32[510*256] blob and, per
 * utterance, slices ONE 256-dim row by token count into the model's `style`
 * input (see kokoro-js dist/kokoro.js `generate_from_ids`). Our voice.pt was
 * exported to exactly that flat format (webui/public/voices/*.bin). We reuse
 * kokoro-js's own phonemization/tokenization (via `generate`, voice "af_heart"
 * => en-us, the same lang_code our voice.pt was built with) and only SWAP the
 * style row for our custom tensor by overriding `generate_from_ids` once.
 */
import { KokoroTTS } from "kokoro-js";
import { Tensor, RawAudio } from "@huggingface/transformers";

const MODEL_ID = "onnx-community/Kokoro-82M-v1.0-ONNX";

export type VoiceKey = "clone" | "baseline" | "blend";
const BIN: Record<VoiceKey, string> = {
  clone: "voices/target_clone.bin",
  baseline: "voices/baseline_hfbeta.bin",
  blend: "voices/blend.bin",
};

export type SynthResult = { url: string; samples: Float32Array; sr: number };

let ttsPromise: Promise<any> | null = null;
let patched = false;
let currentData: Float32Array | null = null;
const binCache = new Map<string, Float32Array>();

function base(p: string) {
  // respect a non-root deploy base path if ever set
  const b = process.env.NEXT_PUBLIC_BASE_PATH || "";
  return `${b}/${p}`.replace(/\/+/g, "/");
}

async function loadBin(url: string): Promise<Float32Array> {
  if (binCache.has(url)) return binCache.get(url)!;
  const buf = await (await fetch(base(url))).arrayBuffer();
  const f = new Float32Array(buf);
  if (f.length !== 510 * 256) {
    throw new Error(`voice bin ${url} wrong length ${f.length}, expected ${510 * 256}`);
  }
  binCache.set(url, f);
  return f;
}

function patch(tts: any) {
  if (patched) return;
  const model = tts.model;
  // mirror of kokoro-js generate_from_ids, but style comes from `currentData`
  tts.generate_from_ids = async (input_ids: any, opts: any = {}) => {
    const speed = opts.speed ?? 1;
    const row = 256 * Math.min(Math.max(input_ids.dims.at(-1) - 2, 0), 509);
    const s = (currentData as Float32Array).slice(row, row + 256);
    const inputs = {
      input_ids,
      style: new Tensor("float32", s, [1, 256]),
      speed: new Tensor("float32", [speed], [1]),
    };
    const { waveform } = await model(inputs);
    return new RawAudio(waveform.data, 24000);
  };
  patched = true;
}

export type LoadProgress = { file?: string; progress: number; status: string };

export async function getTTS(onProgress?: (p: LoadProgress) => void) {
  if (!ttsPromise) {
    ttsPromise = KokoroTTS.from_pretrained(MODEL_ID, {
      dtype: "q8",
      device: "wasm",
      progress_callback: (x: any) => {
        if (onProgress && x) {
          onProgress({
            file: x.file,
            progress: typeof x.progress === "number" ? x.progress : 0,
            status: x.status || "",
          });
        }
      },
    }).then((tts: any) => {
      patch(tts);
      return tts;
    });
  }
  return ttsPromise;
}

export async function synth(
  text: string,
  voice: VoiceKey,
  onProgress?: (p: LoadProgress) => void
): Promise<SynthResult> {
  const tts = await getTTS(onProgress);
  currentData = await loadBin(BIN[voice]);
  const audio = await tts.generate(text.trim() || "Hello.", { voice: "af_heart" });
  const blob: Blob = audio.toBlob();
  return {
    url: URL.createObjectURL(blob),
    samples: audio.audio as Float32Array,
    sr: audio.sampling_rate as number,
  };
}
