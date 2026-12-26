import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import type { ReactNode } from "react";
import { Shell } from "@/components/shell";
import "./globals.css";
import "./product.css";
import "./demo.css";

export const metadata: Metadata = {
  title: { default: "SADA Shield | Arabic voice intelligence", template: "%s | SADA Shield" },
  description: "SADA Shield workspace for explainable Arabic voice fraud and synthetic speech detection.",
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="en" className={GeistSans.variable} suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html:
        'try{var t=localStorage.getItem("sada.theme");document.documentElement.dataset.theme=t==="dark"||(!t&&matchMedia("(prefers-color-scheme: dark)").matches)?"dark":"light"}catch{}'
      }}/></head>
      <body><Shell>{children}</Shell></body>
    </html>
  );
}
