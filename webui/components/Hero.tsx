"use client";
import { motion } from "framer-motion";
import metricsData from "@/public/data/metrics.json";
import type { Metrics } from "@/lib/types";

const m = metricsData as Metrics;

export function Hero() {
  return (
    <section className="relative pt-28 pb-20 sm:pt-36 sm:pb-28">
      <div className="mx-auto max-w-5xl px-5">
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
          className="flex flex-col items-center text-center"
        >
          <span className="chip animate-pulseGlow">Kokoro-82M · Frozen model · Voice cloned by search</span>

          <h1 className="mt-6 text-4xl sm:text-6xl font-bold tracking-tight leading-[1.05]">
            Make a frozen TTS model
            <br />
            <span className="text-gradient">speak in a voice it never learned.</span>
          </h1>

          <p className="mt-6 max-w-2xl text-base sm:text-lg text-muted leading-relaxed">
            No training. No gradients. Every Kokoro voice is just a{" "}
            <span className="text-ink font-medium">256-dim style tensor</span>. We designed a fitness
            function and searched that space until the model sounds like a target speaker - beating the
            best stock voice by{" "}
            <span className="text-ink font-semibold">+{m.improvement_pct}%</span>. Type a sentence below and
            hear it, live, entirely in your browser.
          </p>

          <div className="mt-9 flex flex-wrap items-center justify-center gap-3">
            <a href="#studio" className="btn-primary px-6 py-3 text-sm">Try the live voice studio ↓</a>
            <a href="#story" className="btn-ghost px-6 py-3 text-sm">See how it works</a>
          </div>

          {/* metric ladder */}
          <motion.div
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.35, duration: 0.7 }}
            className="mt-14 grid grid-cols-2 sm:grid-cols-4 gap-3 w-full max-w-3xl"
          >
            {[
              { n: m.baseline.heldout_sim.toFixed(3), l: "Best stock voice", s: "held-out cosine" },
              { n: m.final.heldout_sim.toFixed(3), l: "Our cloned voice", s: "held-out cosine", hot: true },
              { n: `+${m.improvement_pct}%`, l: "Improvement", s: "on unseen sentences", hot: true },
              { n: m.final.nat_pen.toFixed(2), l: "Naturalness penalty", s: "clean · WER-safe" },
            ].map((k, i) => (
              <div key={i} className="glass rounded-2xl px-4 py-5">
                <div className={`text-2xl sm:text-3xl font-bold tracking-tight ${k.hot ? "text-gradient" : "text-ink"}`}>
                  {k.n}
                </div>
                <div className="mt-1.5 text-[13px] text-ink/90">{k.l}</div>
                <div className="text-[11px] text-muted">{k.s}</div>
              </div>
            ))}
          </motion.div>
        </motion.div>
      </div>
    </section>
  );
}
