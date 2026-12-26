import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Inlined at build time so the server can check it runs with the same source.
  env: {
    TENNIS_WEB_BUILD_DATA_SOURCE: process.env.TENNIS_WEB_DATA_SOURCE ?? "",
    TENNIS_WEB_BUILD_AUTH_MODE: process.env.TENNIS_WEB_AUTH_MODE ?? "",
  },
  cacheComponents: true,
  partialPrefetching: true,
  headers() {
    return [
      // The figure of the 3D stage: its address carries a digest of its contents.
      { source: "/body/body.bin", has: [{ type: "query" as const, key: "v" }], headers: [{ key: "Cache-Control", value: "public, max-age=31536000, immutable" }] },
      ...(process.env.TENNIS_WEB_AUTH_MODE === "required"
        ? [{ source: "/matches/:path*", headers: [{ key: "Cache-Control", value: "private, no-store" }] }]
        : []),
    ];
  },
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
