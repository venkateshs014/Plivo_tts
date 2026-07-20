"use client";
import { motion } from "framer-motion";

export function Reveal({
  children,
  delay = 0,
  y = 20,
  className = "",
}: {
  children: React.ReactNode;
  delay?: number;
  y?: number;
  className?: string;
}) {
  return (
    <motion.div
      className={className}
      initial={{ opacity: 0, y }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-80px" }}
      transition={{ duration: 0.6, delay, ease: [0.22, 1, 0.36, 1] }}
    >
      {children}
    </motion.div>
  );
}

export function SectionHeading({
  kicker,
  title,
  sub,
}: {
  kicker: string;
  title: React.ReactNode;
  sub?: React.ReactNode;
}) {
  return (
    <div className="max-w-2xl">
      <Reveal>
        <span className="chip">{kicker}</span>
      </Reveal>
      <Reveal delay={0.05}>
        <h2 className="mt-4 text-3xl sm:text-4xl font-bold tracking-tight text-ink">{title}</h2>
      </Reveal>
      {sub && (
        <Reveal delay={0.1}>
          <p className="mt-3 text-muted leading-relaxed">{sub}</p>
        </Reveal>
      )}
    </div>
  );
}
