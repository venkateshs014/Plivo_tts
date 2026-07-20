import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], variable: "--font-sans", display: "swap" });

export const metadata: Metadata = {
  title: "Voice Cloning in Kokoro-82M - Live Studio",
  description:
    "Find the style tensor that makes a frozen TTS model sound like a target speaker. No training, no gradients - a designed fitness function and a structured search. Beats the best stock voice by +16.8%, and you can hear it live in your browser.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={inter.variable}>
      <body className="font-sans">
        <div className="bg-field" />
        <div className="bg-grid" />
        {children}
      </body>
    </html>
  );
}
