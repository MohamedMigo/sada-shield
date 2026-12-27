import path from "node:path";
import type { NextConfig } from "next";

const config: NextConfig = {
  turbopack: { root: path.resolve(__dirname, "../..") },
  outputFileTracingRoot: path.resolve(__dirname, "../.."),
  agentRules: false,
  devIndicators: false,
  experimental: { proxyTimeout: 115000 },
  async rewrites() {
    const origin = new URL(process.env.SADA_API_ORIGIN || "http://127.0.0.1:8000");
    const live = ["127.0.0.1","localhost","[::1]"].includes(origin.hostname) ? ["/api/v1/live/:path*"] : [];
    return ["/api/v1/health", "/api/v1/fraud/predict", "/api/v1/fraud/explain", "/api/v1/fraud/assessment", "/api/v1/fraud/experimental", "/api/v1/audio/:path*", ...live].map(source => ({
      source, destination: new URL(source, origin).href,
    }));
  },
};

export default config;
