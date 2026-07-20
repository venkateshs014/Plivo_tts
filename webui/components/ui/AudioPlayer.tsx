"use client";
import { useEffect, useRef, useState } from "react";
import { getPeaks } from "@/lib/audio";
import { Waveform } from "./Waveform";

export function AudioPlayer({
  src,
  samples,
  label,
  sublabel,
  score,
  accent = "#38e1ff",
  emphasis = false,
}: {
  src: string | null;
  samples?: Float32Array;
  label: string;
  sublabel?: string;
  score?: number;
  accent?: string;
  emphasis?: boolean;
}) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [peaks, setPeaks] = useState<number[]>(() => Array.from({ length: 96 }, () => 0.05));
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState(0);

  useEffect(() => {
    let alive = true;
    if (samples && samples.length) {
      getPeaks(samples).then((p) => alive && setPeaks(p));
    } else if (src) {
      getPeaks(src).then((p) => alive && setPeaks(p)).catch(() => {});
    }
    return () => { alive = false; };
  }, [src, samples]);

  useEffect(() => {
    const a = audioRef.current;
    if (!a) return;
    const onTime = () => setProgress(a.duration ? a.currentTime / a.duration : 0);
    const onEnd = () => { setPlaying(false); setProgress(0); };
    a.addEventListener("timeupdate", onTime);
    a.addEventListener("ended", onEnd);
    return () => { a.removeEventListener("timeupdate", onTime); a.removeEventListener("ended", onEnd); };
  }, [src]);

  const toggle = () => {
    const a = audioRef.current;
    if (!a || !src) return;
    if (playing) { a.pause(); setPlaying(false); }
    else {
      // pause any other playing audio
      document.querySelectorAll("audio").forEach((el) => el !== a && el.pause());
      a.play(); setPlaying(true);
    }
  };

  return (
    <div
      className={`glass glass-hover rounded-2xl p-4 sm:p-5 ${emphasis ? "ring-1" : ""}`}
      style={emphasis ? { boxShadow: `0 0 0 1px ${accent}44, 0 24px 70px -30px ${accent}55` } : {}}
    >
      <div className="flex items-center gap-3">
        <button
          onClick={toggle}
          disabled={!src}
          aria-label={playing ? "Pause" : "Play"}
          className="shrink-0 grid place-items-center rounded-full disabled:opacity-40 transition-transform active:scale-95"
          style={{ width: 46, height: 46, background: `${accent}1f`, border: `1px solid ${accent}66` }}
        >
          {playing ? (
            <svg width="16" height="16" viewBox="0 0 16 16" fill={accent}><rect x="3" y="2" width="4" height="12" rx="1"/><rect x="9" y="2" width="4" height="12" rx="1"/></svg>
          ) : (
            <svg width="16" height="16" viewBox="0 0 16 16" fill={accent}><path d="M4 2.5v11a.5.5 0 0 0 .77.42l8.5-5.5a.5.5 0 0 0 0-.84l-8.5-5.5A.5.5 0 0 0 4 2.5Z"/></svg>
          )}
        </button>
        <div className="min-w-0 flex-1">
          <div className="flex items-baseline justify-between gap-2">
            <div className="truncate">
              <span className="font-semibold text-ink">{label}</span>
              {sublabel && <span className="ml-2 text-xs text-muted">{sublabel}</span>}
            </div>
            {typeof score === "number" && (
              <span className="font-mono text-sm font-bold tabular-nums" style={{ color: accent }}>
                {score.toFixed(3)}
              </span>
            )}
          </div>
          <div className="mt-2">
            <Waveform peaks={peaks} progress={progress} active={playing} accent={accent} height={44} />
          </div>
        </div>
      </div>
      {src && <audio ref={audioRef} src={src} preload="none" />}
    </div>
  );
}
