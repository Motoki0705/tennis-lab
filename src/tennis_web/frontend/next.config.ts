import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Inlined at build time so the server can check it runs with the same source.
  env: { TENNIS_WEB_BUILD_DATA_SOURCE: process.env.TENNIS_WEB_DATA_SOURCE ?? "" },
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
