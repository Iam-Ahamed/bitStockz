import type { Metadata, Viewport } from "next";
import { IBM_Plex_Mono, Instrument_Sans } from "next/font/google";
import "./globals.css";

// Interface type: Instrument Sans (compact, slightly condensed, reads well at 12-13px).
const ui = Instrument_Sans({
  subsets: ["latin"],
  variable: "--font-ui",
  display: "swap",
});

// Numbers and tickers: IBM Plex Mono (tabular, clear zero, good at small sizes).
const num = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-num",
  display: "swap",
});

export const metadata: Metadata = {
  title: "bitStockz | Indian equity intelligence terminal",
  description:
    "NSE and BSE market intelligence: ranked signals, Smart Money Concepts, ICT killzones and risk-managed trade plans.",
};

export const viewport: Viewport = {
  themeColor: "#0c1014",
  colorScheme: "dark",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${ui.variable} ${num.variable} dark`}>
      <body className="min-h-screen bg-canvas text-ink antialiased">
        <div
          role="region"
          aria-label="Research preview notice"
          className="border-b border-amber-500/40 bg-amber-950/90 px-4 py-1.5 text-center text-xs font-medium text-amber-100"
        >
          Research preview: no validated edge. Not investment advice.
        </div>
        {children}
      </body>
    </html>
  );
}
