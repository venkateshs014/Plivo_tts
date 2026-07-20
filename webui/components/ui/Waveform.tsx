"use client";
import { useEffect, useRef } from "react";

export function Waveform({
  peaks,
  progress = 0,
  active = false,
  accent = "#38e1ff",
  height = 56,
}: {
  peaks: number[];
  progress?: number;
  active?: boolean;
  accent?: string;
  height?: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const raf = useRef<number>(0);
  const t = useRef(0);

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const ctx = cv.getContext("2d")!;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    const draw = () => {
      const w = cv.clientWidth, h = cv.clientHeight;
      cv.width = w * dpr; cv.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const n = peaks.length || 1;
      const gap = 2;
      const bw = Math.max(1.5, w / n - gap);
      t.current += 0.05;
      for (let i = 0; i < n; i++) {
        const x = i * (bw + gap);
        let mag = peaks[i] ?? 0.04;
        if (active) mag = Math.min(1, mag * (0.85 + 0.35 * Math.sin(t.current + i * 0.5)));
        const bh = Math.max(2, mag * (h - 4));
        const played = i / n <= progress;
        ctx.fillStyle = played ? accent : "rgba(150,170,210,0.28)";
        const y = (h - bh) / 2;
        const r = Math.min(bw / 2, 2);
        ctx.beginPath();
        ctx.roundRect(x, y, bw, bh, r);
        ctx.fill();
      }
    };

    const loop = () => { draw(); raf.current = requestAnimationFrame(loop); };
    if (active) loop(); else draw();
    return () => cancelAnimationFrame(raf.current);
  }, [peaks, progress, active, accent]);

  return <canvas ref={ref} style={{ width: "100%", height }} />;
}
