"use client";
import { useRef, useState } from "react";
import { SectionHeading, Reveal } from "./ui/Reveal";
import { AudioPlayer } from "./ui/AudioPlayer";
import metricsData from "@/public/data/metrics.json";
import type { Metrics } from "@/lib/types";
import type { VoiceKey, SynthResult, LoadProgress } from "@/lib/kokoro";

const m = metricsData as Metrics;

const VOICES: { key: VoiceKey; label: string; desc: string; accent: string }[] = [
  { key: "clone", label: "Cloned target", desc: "our voice.pt", accent: "#3ef0b8" },
  { key: "blend", label: "Blend (Stage B)", desc: "if_sara+hf_beta+hm_omega", accent: "#8b7dff" },
  { key: "baseline", label: "Baseline", desc: "best stock voice", accent: "#8b97b0" },
];

const PRESETS = m.demo.map((d) => d.text);

export function LiveStudio() {
  const [text, setText] = useState(PRESETS[0]);
  const [voice, setVoice] = useState<VoiceKey>("clone");
  const [state, setState] = useState<"idle" | "loading" | "generating" | "ready" | "error">("idle");
  const [loadPct, setLoadPct] = useState(0);
  const [result, setResult] = useState<SynthResult | null>(null);
  const [err, setErr] = useState<string>("");
  const modelReady = useRef(false);

  const accent = VOICES.find((v) => v.key === voice)!.accent;

  async function generate() {
    setErr("");
    setResult(null);
    try {
      const { synth } = await import("@/lib/kokoro");
      if (!modelReady.current) {
        setState("loading");
        // warm the model with a progress callback
        await import("@/lib/kokoro").then(({ getTTS }) =>
          getTTS((p: LoadProgress) => setLoadPct(Math.round(p.progress || 0)))
        );
        modelReady.current = true;
      }
      setState("generating");
      const r = await synth(text, voice);
      setResult(r);
      setState("ready");
    } catch (e: any) {
      console.error(e);
      // fallback: if a pre-rendered demo exists for this exact text + clone voice
      const demo = m.demo.find((d) => d.text === text);
      if (voice === "clone" && demo) {
        setResult({ url: `/${demo.file}`, samples: new Float32Array(), sr: 24000 });
        setState("ready");
        setErr("Live WASM synthesis unavailable here — playing the pre-rendered clone instead.");
      } else {
        setErr(e?.message || "Generation failed.");
        setState("error");
      }
    }
  }

  const busy = state === "loading" || state === "generating";

  return (
    <section id="studio" className="relative py-20 sm:py-28">
      <div className="mx-auto max-w-5xl px-5">
        <SectionHeading
          kicker="Live · runs 100% in your browser"
          title={<>The Voice Studio</>}
          sub={
            <>
              Kokoro-82M is compiled to WebAssembly and runs client-side — no server, no upload. We inject
              our searched <span className="text-ink font-mono text-sm">[510×256]</span> style tensor as the
              voice. Type anything and hear the cloned speaker. First run downloads the ~86M-param model
              once (~80&nbsp;MB), then it&apos;s instant.
            </>
          }
        />

        <Reveal delay={0.1} className="mt-10">
          <div className="glass rounded-3xl p-5 sm:p-7">
            {/* voice selector */}
            <div className="flex flex-wrap gap-2">
              {VOICES.map((v) => (
                <button
                  key={v.key}
                  onClick={() => setVoice(v.key)}
                  data-active={voice === v.key}
                  className="btn-ghost px-4 py-2 text-sm"
                  style={voice === v.key ? { borderColor: `${v.accent}99`, background: `${v.accent}14`, color: "#fff" } : {}}
                >
                  <span className="font-semibold">{v.label}</span>
                  <span className="ml-2 text-xs text-muted">{v.desc}</span>
                </button>
              ))}
            </div>

            {/* textarea */}
            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              rows={3}
              maxLength={280}
              placeholder="Type a sentence to speak in the cloned voice…"
              className="mt-4 w-full resize-none rounded-2xl bg-bg0/60 border border-line focus:border-cyan/60 outline-none p-4 text-ink placeholder:text-muted/70 leading-relaxed transition-colors"
            />

            {/* presets */}
            <div className="mt-3 flex flex-wrap gap-2">
              {PRESETS.slice(0, 5).map((p, i) => (
                <button
                  key={i}
                  onClick={() => setText(p)}
                  className="text-xs text-muted hover:text-ink border border-line hover:border-cyan/40 rounded-full px-3 py-1.5 transition-colors truncate max-w-[240px]"
                  title={p}
                >
                  {p.length > 42 ? p.slice(0, 42) + "…" : p}
                </button>
              ))}
            </div>

            {/* actions */}
            <div className="mt-5 flex items-center gap-4">
              <button onClick={generate} disabled={busy} className="btn-primary px-7 py-3 text-sm">
                {state === "loading" ? `Loading model… ${loadPct}%` : state === "generating" ? "Synthesizing…" : "▶ Generate speech"}
              </button>
              {busy && (
                <div className="flex-1 h-1.5 rounded-full bg-line overflow-hidden">
                  <div
                    className="h-full rounded-full transition-[width] duration-300"
                    style={{
                      width: state === "loading" ? `${loadPct}%` : "100%",
                      background: "linear-gradient(90deg,#38e1ff,#8b7dff)",
                      animation: state === "generating" ? "pulseGlow 1.2s ease-in-out infinite" : undefined,
                    }}
                  />
                </div>
              )}
            </div>

            {err && <p className="mt-4 text-sm text-amber/90">{err}</p>}

            {/* result */}
            {result && (
              <div className="mt-6">
                <AudioPlayer
                  src={result.url}
                  samples={result.samples.length ? result.samples : undefined}
                  label={VOICES.find((v) => v.key === voice)!.label}
                  sublabel="generated just now"
                  accent={accent}
                  emphasis
                />
                <p className="mt-3 text-xs text-muted">
                  Note: live-typed audio is played, not scored — Resemblyzer (the similarity model) has no
                  in-browser build, so we never show a fabricated number here. The verified similarity
                  metrics live in the sections below.
                </p>
              </div>
            )}
          </div>
        </Reveal>
      </div>
    </section>
  );
}
