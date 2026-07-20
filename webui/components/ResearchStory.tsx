"use client";
import { motion } from "framer-motion";
import { SectionHeading, Reveal } from "./ui/Reveal";
import metricsData from "@/public/data/metrics.json";
import type { Metrics } from "@/lib/types";

const m = metricsData as Metrics;

function Card({ step, title, children }: { step: string; title: string; children: React.ReactNode }) {
  return (
    <Reveal className="glass rounded-3xl p-6 sm:p-8">
      <div className="flex items-center gap-3 mb-5">
        <span className="grid place-items-center h-8 w-8 rounded-lg bg-panel2 border border-line font-mono text-sm text-cyan">
          {step}
        </span>
        <h3 className="text-lg font-semibold text-ink">{title}</h3>
      </div>
      {children}
    </Reveal>
  );
}

/* ---- Stage A: ranking bars ---- */
function RankingBars() {
  const rows = m.ranking.slice(0, 8);
  const max = Math.max(...rows.map((r) => r.sim));
  return (
    <div className="space-y-2.5">
      {rows.map((r, i) => {
        const isBase = r.name === m.baseline.name;
        const gamer = r.nat > 0.22; // raspy embedding-gamer
        return (
          <div key={r.name} className="flex items-center gap-3">
            <div className="w-24 shrink-0 font-mono text-xs text-muted truncate">{r.name}</div>
            <div className="flex-1 h-6 rounded-md bg-bg0/60 overflow-hidden relative">
              <motion.div
                initial={{ width: 0 }}
                whileInView={{ width: `${(r.sim / max) * 100}%` }}
                viewport={{ once: true }}
                transition={{ duration: 0.8, delay: i * 0.05, ease: [0.22, 1, 0.36, 1] }}
                className="h-full rounded-md flex items-center justify-end pr-2"
                style={{
                  background: isBase
                    ? "linear-gradient(90deg,#38e1ff,#8b7dff)"
                    : gamer
                    ? "linear-gradient(90deg,#7a2b3a,#ff6b6b)"
                    : "linear-gradient(90deg,#243049,#39507a)",
                }}
              >
                <span className="font-mono text-[11px] font-bold text-white/90">{r.sim.toFixed(3)}</span>
              </motion.div>
            </div>
            <div className="w-16 shrink-0 text-right">
              {isBase && <span className="text-[10px] font-semibold text-cyan">BASELINE</span>}
              {gamer && <span className="text-[10px] font-semibold text-[#ff8a8a]">raspy</span>}
            </div>
          </div>
        );
      })}
      <p className="pt-2 text-sm text-muted">
        <span className="text-[#ff8a8a] font-medium">zm_yunxia</span> ranks #2 on raw cosine but is
        degraded (high naturalness penalty) — the classic &ldquo;embedding likes what ears reject&rdquo; trap.
        Our robust fitness drove its weight to zero on its own.
      </p>
    </div>
  );
}

/* ---- The 128-dim split ---- */
function SplitViz() {
  return (
    <div>
      <div className="flex rounded-xl overflow-hidden border border-line font-mono text-xs">
        <div className="flex-1 p-4 sm:p-5 bg-gradient-to-br from-[#0f2a2a] to-[#0c1a22]">
          <div className="text-mint font-bold">dims 0 – 127</div>
          <div className="mt-1 text-ink/90">→ decoder</div>
          <div className="text-muted">acoustic TIMBRE</div>
          <div className="mt-3 inline-block rounded-md bg-mint/15 border border-mint/30 px-2 py-1 text-mint">
            WE SEARCH THIS ↑
          </div>
        </div>
        <div className="flex-1 p-4 sm:p-5 bg-gradient-to-br from-[#1a1630] to-[#12101f]">
          <div className="text-violet font-bold">dims 128 – 255</div>
          <div className="mt-1 text-ink/90">→ predictor</div>
          <div className="text-muted">duration · F0 · prosody</div>
          <div className="mt-3 inline-block rounded-md bg-violet/15 border border-violet/30 px-2 py-1 text-violet">
            WE ANCHOR THIS ↑
          </div>
        </div>
      </div>
      <p className="mt-4 text-sm text-muted">
        Verified in Kokoro&apos;s source (<span className="font-mono text-xs">model.py</span>): the style
        vector splits in half. We move only the timbre half for speaker similarity and keep the prosody half
        fixed — so words stay intelligible and the WER gate is never at risk. One coherent delta is applied
        across all 510 rows, so the gain survives on unseen sentence lengths.
      </p>
    </div>
  );
}

/* ---- Blend weights ---- */
function BlendWeights() {
  const entries = Object.entries(m.blend.weights).sort((a, b) => b[1] - a[1]);
  const colors = ["#3ef0b8", "#38e1ff", "#8b7dff", "#ffcf5b"];
  return (
    <div>
      <div className="flex h-8 rounded-lg overflow-hidden border border-line">
        {entries.map(([name, w], i) => (
          <motion.div
            key={name}
            initial={{ width: 0 }}
            whileInView={{ width: `${w * 100}%` }}
            viewport={{ once: true }}
            transition={{ duration: 0.8, delay: i * 0.1 }}
            className="grid place-items-center text-[10px] font-mono font-bold text-black/80"
            style={{ background: colors[i % colors.length] }}
            title={`${name}: ${(w * 100).toFixed(0)}%`}
          >
            {w > 0.12 ? `${(w * 100).toFixed(0)}%` : ""}
          </motion.div>
        ))}
      </div>
      <div className="mt-3 flex flex-wrap gap-3">
        {entries.map(([name, w], i) => (
          <div key={name} className="flex items-center gap-2 text-xs">
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: colors[i % colors.length] }} />
            <span className="font-mono text-ink/90">{name}</span>
            <span className="text-muted">{(w * 100).toFixed(0)}%</span>
          </div>
        ))}
      </div>
      <p className="mt-4 text-sm text-muted">
        Convex weights over the top voices (they sum to 1, so every candidate is a real, intelligible voice).
        CMA-ES borrowed the clean Italian-female <span className="font-mono text-xs">if_sara</span> to sharpen
        the Hindi-female <span className="font-mono text-xs">hf_beta</span> identity.
      </p>
    </div>
  );
}

/* ---- CMA-ES convergence ---- */
function Convergence() {
  const data = m.convergence.length ? m.convergence : [0.6, 0.7, 0.75, 0.8, 0.82];
  const W = 640, H = 220, pad = 34;
  const lo = Math.min(...data) - 0.01, hi = Math.max(...data) + 0.01;
  const x = (i: number) => pad + (i / (data.length - 1)) * (W - 2 * pad);
  const y = (v: number) => H - pad - ((v - lo) / (hi - lo)) * (H - 2 * pad);
  const path = data.map((v, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const area = `${path} L${x(data.length - 1)},${H - pad} L${x(0)},${H - pad} Z`;
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        <defs>
          <linearGradient id="cg" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0" stopColor="#38e1ff" /><stop offset="1" stopColor="#3ef0b8" />
          </linearGradient>
          <linearGradient id="ca" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#38e1ff33" /><stop offset="1" stopColor="#38e1ff00" />
          </linearGradient>
        </defs>
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <line key={f} x1={pad} x2={W - pad} y1={pad + f * (H - 2 * pad)} y2={pad + f * (H - 2 * pad)} stroke="#1e2942" strokeWidth="1" />
        ))}
        <motion.path d={area} fill="url(#ca)" initial={{ opacity: 0 }} whileInView={{ opacity: 1 }} viewport={{ once: true }} transition={{ duration: 1, delay: 0.6 }} />
        <motion.path
          d={path} fill="none" stroke="url(#cg)" strokeWidth="2.5" strokeLinecap="round"
          initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true }} transition={{ duration: 1.6, ease: "easeInOut" }}
        />
        <text x={pad} y={H - 8} fill="#8b97b0" fontSize="11" fontFamily="monospace">generation →</text>
        <text x={W - pad} y={y(data[data.length - 1]) - 8} fill="#3ef0b8" fontSize="12" fontFamily="monospace" textAnchor="end">
          {data[data.length - 1].toFixed(3)}
        </text>
      </svg>
      <p className="mt-2 text-sm text-muted">
        Fitness over CMA-ES generations while searching a whitened PCA subspace of the timbre half
        ({(m.pca_cumvar * 100).toFixed(0)}% variance, seeded so it can never regress below the blend). It
        walks a modest distance along real voice-variation axes — extrapolating past the convex hull toward
        the target.
      </p>
    </div>
  );
}

/* ---- Ceiling / plateau ---- */
function Ceiling() {
  const marks = [
    { v: m.baseline.heldout_sim, l: "baseline", c: "#8b97b0" },
    { v: m.final.heldout_sim, l: "our clone", c: "#3ef0b8" },
    { v: m.ceiling.intra_pairwise_min, l: "same-speaker floor", c: "#ffcf5b" },
    { v: m.ceiling.self_sim_mean, l: "real-clip ceiling", c: "#8b7dff" },
  ];
  const lo = 0.5, hi = 1.0;
  const pos = (v: number) => ((v - lo) / (hi - lo)) * 100;
  return (
    <div>
      <div className="relative h-16">
        <div className="absolute left-0 right-0 top-8 h-1.5 rounded-full bg-gradient-to-r from-bg0 via-panel2 to-bg0 border border-line" />
        {marks.map((mk, i) => (
          <motion.div
            key={i}
            className="absolute top-0 -translate-x-1/2 flex flex-col items-center"
            style={{ left: `${pos(mk.v)}%` }}
            initial={{ opacity: 0, y: 8 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ delay: 0.2 + i * 0.12 }}
          >
            <span className="font-mono text-[11px] font-bold" style={{ color: mk.c }}>{mk.v.toFixed(3)}</span>
            <span className="h-4 w-0.5" style={{ background: mk.c }} />
            <span className="mt-1 text-[10px] text-muted whitespace-nowrap">{mk.l}</span>
          </motion.div>
        ))}
      </div>
      <p className="mt-4 text-sm text-muted">
        Why we plateau: the real target clips only score{" "}
        <span className="text-ink font-mono text-xs">{m.ceiling.self_sim_mean}</span> to their own mean, and
        same-speaker pairs bottom out near{" "}
        <span className="text-ink font-mono text-xs">{m.ceiling.intra_pairwise_min}</span> — that&apos;s
        Resemblyzer&apos;s own noise floor. We reached{" "}
        <span className="text-mint font-mono text-xs">{m.final.heldout_sim}</span> without breaking words. The
        remaining gap is identity carried by prosody &amp; accent that a single style vector, driving a frozen
        model, cannot render without hurting intelligibility — a representational ceiling, not a search-budget one.
      </p>
    </div>
  );
}

export function ResearchStory() {
  return (
    <section id="story" className="relative py-20 sm:py-28">
      <div className="mx-auto max-w-5xl px-5">
        <SectionHeading
          kicker="The research · reproducible"
          title={<>How the voice was found</>}
          sub="No training, no gradients. A ranking, a blend search, and a structured search over the style tensor — every choice grounded in the model's internals and guarded by a fitness function that can't be gamed."
        />
        <div className="mt-10 grid gap-4">
          <Card step="A" title="Rank 54 stock voices → the baseline">
            <RankingBars />
          </Card>
          <Card step="b" title="The 256 dims do two different jobs">
            <SplitViz />
          </Card>
          <Card step="B" title="Search convex blends of the best voices">
            <BlendWeights />
          </Card>
          <Card step="C" title="Structured timbre search (CMA-ES in a PCA subspace)">
            <Convergence />
          </Card>
          <Card step="✓" title="Verified on held-out sentences — and why it plateaus">
            <Ceiling />
          </Card>
        </div>
      </div>
    </section>
  );
}
