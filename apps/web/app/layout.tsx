import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import type { ReactNode } from "react";
import { Shell } from "@/components/shell";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "Workspace overview | SADA Shield", template: "%s | SADA Shield" },
  description: "SADA Shield workspace for explainable Arabic voice fraud and synthetic speech detection.",
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="en" className={GeistSans.variable}>
      <body><Shell>{children}</Shell></body>
    </html>
  );
}
