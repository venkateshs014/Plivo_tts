"use client";
import { SectionHeading, Reveal } from "./ui/Reveal";
import { AudioPlayer } from "./ui/AudioPlayer";
import metricsData from "@/public/data/metrics.json";
import type { Metrics } from "@/lib/types";

const m = metricsData as Metrics;

export function ABListen() {
  return (
    <section id="listen" className="relative py-20 sm:py-28">
      <div className="mx-auto max-w-5xl px-5">
        <SectionHeading
          kicker="Blind A/B · your own ears"
          title={<>Hear the difference</>}
          sub={
            <>
              First, the real target speaker. Then the same held-out sentence - never used during the
              search - spoken by the best stock voice versus our clone, each with its verified Resemblyzer
              cosine to the target. Higher is closer.
            </>
          }
        />

        {/* real target reference clips */}
        <Reveal delay={0.1} className="mt-10">
          <div className="glass rounded-3xl p-5 sm:p-6">
            <div className="flex items-center gap-2 mb-4">
              <span className="h-2 w-2 rounded-full bg-mint animate-pulseGlow" />
              <h3 className="font-semibold text-ink">The target speaker - real recordings</h3>
            </div>
            <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {m.reference_clips.slice(0, 3).map((c, i) => (
                <AudioPlayer key={i} src={`/${c}`} label={`Reference ${i + 1}`} sublabel="real target" accent="#3ef0b8" />
              ))}
            </div>
          </div>
        </Reveal>

        {/* per-sentence A/B */}
        <div className="mt-6 space-y-4">
          {m.ab.map((row, i) => {
            const delta = row.final_sim - row.baseline_sim;
            return (
              <Reveal key={row.idx} delay={0.05 * i}>
                <div className="glass rounded-3xl p-5 sm:p-6">
                  <div className="flex items-start justify-between gap-4 mb-4">
                    <p className="text-ink/90 italic">&ldquo;{row.text}&rdquo;</p>
                    <span
                      className="shrink-0 font-mono text-xs font-bold rounded-full px-3 py-1.5"
                      style={{ background: "rgba(62,240,184,0.12)", color: "#3ef0b8", border: "1px solid rgba(62,240,184,0.3)" }}
                    >
                      +{delta.toFixed(3)} closer
                    </span>
                  </div>
                  <div className="grid sm:grid-cols-2 gap-3">
                    <AudioPlayer
                      src={`/audio/ab/s${row.idx}_baseline.wav`}
                      label="Baseline"
                      sublabel="best stock voice"
                      score={row.baseline_sim}
                      accent="#8b97b0"
                    />
                    <AudioPlayer
                      src={`/audio/ab/s${row.idx}_final.wav`}
                      label="Our clone"
                      sublabel="voice.pt"
                      score={row.final_sim}
                      accent="#3ef0b8"
                      emphasis
                    />
                  </div>
                </div>
              </Reveal>
            );
          })}
        </div>
      </div>
    </section>
  );
}
