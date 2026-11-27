import type { NextConfig } from "next";

const config: NextConfig = {
  agentRules: false,
  devIndicators: false,
  async rewrites() {
    const origin = new URL(process.env.SADA_API_ORIGIN || "http://127.0.0.1:8000");
    return [{ source: "/api/v1/health", destination: new URL("/api/v1/health", origin).href }];
  },
};

export default config;
