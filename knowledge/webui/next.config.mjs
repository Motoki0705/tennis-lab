/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  distDir: process.env.KNOWLEDGE_NEXT_DIST ?? ".next",
  // The knowledge nodes live one level up (knowledge/nodes); allow reading them.
  experimental: {
    outputFileTracingIncludes: {
      "/*": [
        "../nodes/**/*.md",
        "../reading_library/**/*.md",
        "../citation_map/**/*.md",
        "../summary.md",
        "../registry/tasks.yaml",
        "../runs/**/curves.png",
        "../runs/**/*.png",
        "../runs/**/*.gif",
      ],
    },
  },
};

export default nextConfig;
