import { Nav } from "@/components/Nav";
import { Hero } from "@/components/Hero";
import { LiveStudio } from "@/components/LiveStudio";
import { ABListen } from "@/components/ABListen";
import { ResearchStory } from "@/components/ResearchStory";

export default function Page() {
  return (
    <main id="top" className="relative">
      <Nav />
      <Hero />
      <div className="mx-auto max-w-5xl px-5"><hr className="hr-glow" /></div>
      <LiveStudio />
      <div className="mx-auto max-w-5xl px-5"><hr className="hr-glow" /></div>
      <ABListen />
      <div className="mx-auto max-w-5xl px-5"><hr className="hr-glow" /></div>
      <ResearchStory />

      <footer className="border-t border-line/60 mt-10">
        <div className="mx-auto max-w-5xl px-5 py-10 flex flex-col sm:flex-row items-center justify-between gap-4 text-sm text-muted">
          <p>
            Kokoro-82M · frozen model, searched voice space · Resemblyzer-only fitness · CPU.
          </p>
          <p className="font-mono text-xs">
            baseline 0.597 → <span className="text-mint">0.698</span> held-out · +16.8%
          </p>
        </div>
      </footer>
    </main>
  );
}
