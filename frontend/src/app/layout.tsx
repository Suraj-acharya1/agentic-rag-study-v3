import type { Metadata, Viewport } from "next";
import "katex/dist/katex.min.css";
import "./globals.css";

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  maximumScale: 5,
  viewportFit: "cover",
  themeColor: [
    { media: "(prefers-color-scheme: dark)", color: "#0e0e10" },
    { media: "(prefers-color-scheme: light)", color: "#f8f9fb" },
  ],
};

export const metadata: Metadata = {
  title: "StudyRAG · Multi-Subject Agentic Study Workspace",
  description:
    "Multi-subject Agentic RAG study workspace with grounded page-level citations, flashcards, and student analytics.",
  manifest: "/manifest.json",
  appleWebApp: {
    capable: true,
    title: "StudyRAG",
    statusBarStyle: "black-translucent",
  },
  icons: {
    icon: "/icons/icon-192.svg",
    apple: "/icons/icon-192.svg",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      data-theme="dark"
      style={
        {
          "--font-inter": "'Inter', ui-sans-serif, system-ui, sans-serif",
          "--font-newsreader": "'Newsreader', Georgia, serif",
          "--font-jetbrains-mono": "'JetBrains Mono', ui-monospace, monospace",
        } as React.CSSProperties
      }
      suppressHydrationWarning
    >
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap"
          rel="stylesheet"
        />
      </head>
      <body className="antialiased overflow-x-hidden selection:bg-[#3B82F6]/30 selection:text-white">
        {children}
      </body>
    </html>
  );
}