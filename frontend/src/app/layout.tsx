import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
});

export const metadata: Metadata = {
  title: "bitStockz | Indian Equity Quantitative Intelligence Terminal",
  description:
    "AI-powered NSE & BSE multi-engine market intelligence, Smart Money Concepts, ICT killzones, and risk-managed trading signals.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrainsMono.variable} dark`}>
      <body className="min-h-screen bg-[#0b0f17] text-slate-200 antialiased selection:bg-sky-500/30">
        {children}
      </body>
    </html>
  );
}
