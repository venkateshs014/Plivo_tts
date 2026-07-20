"use client";

let _ctx: AudioContext | null = null;
export function audioCtx(): AudioContext {
  if (!_ctx) _ctx = new (window.AudioContext || (window as any).webkitAudioContext)();
  return _ctx;
}

const peakCache = new Map<string, number[]>();

/** Downsample an audio source into `buckets` normalized peak magnitudes (0..1). */
export async function getPeaks(src: string | Float32Array, buckets = 96): Promise<number[]> {
  const key = typeof src === "string" ? src : "buf:" + src.length;
  if (typeof src === "string" && peakCache.has(key)) return peakCache.get(key)!;

  let data: Float32Array;
  if (typeof src === "string") {
    const buf = await (await fetch(src)).arrayBuffer();
    const decoded = await audioCtx().decodeAudioData(buf.slice(0));
    data = decoded.getChannelData(0);
  } else {
    data = src;
  }

  const block = Math.floor(data.length / buckets) || 1;
  const peaks: number[] = [];
  let max = 1e-6;
  for (let i = 0; i < buckets; i++) {
    let sum = 0;
    const start = i * block;
    for (let j = 0; j < block; j++) sum += Math.abs(data[start + j] || 0);
    const v = sum / block;
    peaks.push(v);
    if (v > max) max = v;
  }
  const norm = peaks.map((p) => Math.min(1, (p / max) ** 0.8));
  if (typeof src === "string") peakCache.set(key, norm);
  return norm;
}
