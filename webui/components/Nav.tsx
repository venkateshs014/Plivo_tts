"use client";
export function Nav() {
  return (
    <nav className="fixed top-0 inset-x-0 z-50">
      <div className="mx-auto max-w-5xl px-5">
        <div className="mt-4 glass rounded-2xl px-4 sm:px-5 py-3 flex items-center justify-between">
          <a href="#top" className="flex items-center gap-2.5">
            <span className="relative grid place-items-center h-7 w-7 rounded-lg" style={{ background: "linear-gradient(135deg,#38e1ff,#8b7dff)" }}>
              <span className="absolute inset-0 rounded-lg blur-md opacity-60" style={{ background: "linear-gradient(135deg,#38e1ff,#8b7dff)" }} />
              <svg width="15" height="15" viewBox="0 0 16 16" fill="#05070d" className="relative"><path d="M8 1a2 2 0 0 1 2 2v5a2 2 0 1 1-4 0V3a2 2 0 0 1 2-2Zm-4 6a4 4 0 0 0 8 0h1.2a5.2 5.2 0 0 1-4.4 5.14V15H7v-1.86A5.2 5.2 0 0 1 2.8 8H4Z"/></svg>
            </span>
            <span className="font-semibold tracking-tight">Kokoro <span className="text-muted">VoiceClone</span></span>
          </a>
          <div className="hidden sm:flex items-center gap-6 text-sm text-muted">
            <a href="#studio" className="hover:text-ink transition-colors">Studio</a>
            <a href="#listen" className="hover:text-ink transition-colors">Listen</a>
            <a href="#story" className="hover:text-ink transition-colors">Research</a>
          </div>
          <div className="flex items-center gap-2 text-[11px] font-mono text-mint">
            <span className="h-1.5 w-1.5 rounded-full bg-mint animate-pulseGlow" />
            runs in-browser
          </div>
        </div>
      </div>
    </nav>
  );
}
