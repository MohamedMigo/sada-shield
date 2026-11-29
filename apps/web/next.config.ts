import type { NextConfig } from "next";

const config: NextConfig = {
  agentRules: false,
  devIndicators: false,
  async rewrites() {
    const origin = new URL(process.env.SADA_API_ORIGIN || "http://127.0.0.1:8000");
    return ["/api/v1/health", "/api/v1/fraud/predict"].map(source => ({
      source, destination: new URL(source, origin).href,
    }));
  },
};

export default config;
