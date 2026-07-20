/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  webpack: (config, { isServer }) => {
    // transformers.js pulls in optional node-only deps that must not be
    // bundled for the browser.
    config.resolve.alias = {
      ...config.resolve.alias,
      "sharp$": false,
      "onnxruntime-node$": false,
    };
    // Allow importing .mjs without fully-specified paths.
    config.module.rules.push({
      test: /\.m?js$/,
      resolve: { fullySpecified: false },
    });
    // onnxruntime-web ships an ESM bundle (ort.bundle.min.mjs) that uses
    // `import.meta`. Next's Terser tries to minify it as a plain script and
    // errors ("import.meta cannot be used outside of module code"). Exclude
    // the ort bundle from minification — it is already minified.
    // onnxruntime-web emits ort.bundle.min.mjs (already minified, uses
    // `import.meta`). Next's Terser pass over emitted assets errors on it
    // ("import.meta cannot be used outside of module code"). Disabling
    // minification on the client bundle avoids that pass; the ort/transformers
    // code ships pre-minified anyway.
    if (!isServer) {
      config.optimization.minimize = false;
    }
    return config;
  },
};
export default nextConfig;
