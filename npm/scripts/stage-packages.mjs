#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../..");

const PLATFORMS = [
  { key: "darwin-arm64", pkg: "@polyinvoker/cli-darwin-arm64", os: "darwin", cpu: "arm64", exe: "polyinvoker" },
  { key: "darwin-x64", pkg: "@polyinvoker/cli-darwin-x64", os: "darwin", cpu: "x64", exe: "polyinvoker" },
  { key: "linux-x64", pkg: "@polyinvoker/cli-linux-x64", os: "linux", cpu: "x64", libc: ["glibc"], exe: "polyinvoker" },
  { key: "linux-arm64", pkg: "@polyinvoker/cli-linux-arm64", os: "linux", cpu: "arm64", libc: ["glibc"], exe: "polyinvoker" },
  { key: "win32-x64", pkg: "@polyinvoker/cli-win32-x64", os: "win32", cpu: "x64", exe: "polyinvoker.exe" },
];

function parseArgs(argv) {
  const opts = {
    version: null,
    binariesDir: null,
    outDir: path.join(repoRoot, "dist", "npm"),
    allowPartial: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--version") opts.version = argv[++i];
    else if (arg === "--binaries-dir") opts.binariesDir = path.resolve(argv[++i]);
    else if (arg === "--out-dir") opts.outDir = path.resolve(argv[++i]);
    else if (arg === "--allow-partial") opts.allowPartial = true;
    else throw new Error(`Unknown argument: ${arg}`);
  }
  if (!opts.version) {
    const cargoToml = fs.readFileSync(path.join(repoRoot, "Cargo.toml"), "utf8");
    const match = cargoToml.match(/^version\s*=\s*"([^"]+)"/m);
    if (!match) throw new Error("Could not infer workspace version from Cargo.toml");
    opts.version = match[1];
  }
  opts.version = opts.version.replace(/^v/, "");
  if (!opts.binariesDir) {
    throw new Error("Missing required --binaries-dir <dir>");
  }
  return opts;
}

function copyFile(src, dst, mode) {
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.copyFileSync(src, dst);
  if (mode !== undefined && process.platform !== "win32") {
    fs.chmodSync(dst, mode);
  }
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  fs.rmSync(opts.outDir, { recursive: true, force: true });
  fs.mkdirSync(opts.outDir, { recursive: true });

  const stagedPlatforms = [];
  for (const plat of PLATFORMS) {
    const binSrc = path.join(opts.binariesDir, plat.key, plat.exe);
    if (!fs.existsSync(binSrc)) {
      if (opts.allowPartial) continue;
      throw new Error(`Missing platform binary for ${plat.key}: ${binSrc}`);
    }

    const pkgDir = path.join(opts.outDir, "platforms", plat.key);
    copyFile(binSrc, path.join(pkgDir, "bin", plat.exe), plat.os === "win32" ? undefined : 0o755);
    copyFile(path.join(repoRoot, "LICENSE-MIT"), path.join(pkgDir, "LICENSE-MIT"));
    copyFile(path.join(repoRoot, "LICENSE-APACHE"), path.join(pkgDir, "LICENSE-APACHE"));

    const pkgJson = {
      name: plat.pkg,
      version: opts.version,
      description: `Prebuilt PolyInvoker native binary for ${plat.key}`,
      license: "MIT OR Apache-2.0",
      homepage: "https://github.com/polyinvoker/polyinvoker",
      repository: {
        type: "git",
        url: "git+https://github.com/polyinvoker/polyinvoker.git",
      },
      os: [plat.os],
      cpu: [plat.cpu],
      ...(plat.libc ? { libc: plat.libc } : {}),
      files: ["bin/", "LICENSE-MIT", "LICENSE-APACHE"],
      preferUnplugged: true,
    };
    fs.writeFileSync(path.join(pkgDir, "package.json"), `${JSON.stringify(pkgJson, null, 2)}\n`);
    stagedPlatforms.push({ ...plat, dir: pkgDir });
  }

  if (stagedPlatforms.length === 0) {
    throw new Error(`No platform binaries found inside ${opts.binariesDir}`);
  }

  // Stage main `polyinvoker` launcher package
  const mainSrcDir = path.join(repoRoot, "npm", "polyinvoker");
  const mainOutDir = path.join(opts.outDir, "polyinvoker");
  const basePkg = JSON.parse(fs.readFileSync(path.join(mainSrcDir, "package.json"), "utf8"));
  basePkg.version = opts.version;
  basePkg.optionalDependencies = Object.fromEntries(
    PLATFORMS.map((p) => [p.pkg, opts.version])
  );

  fs.mkdirSync(mainOutDir, { recursive: true });
  fs.writeFileSync(path.join(mainOutDir, "package.json"), `${JSON.stringify(basePkg, null, 2)}\n`);
  copyFile(path.join(mainSrcDir, "bin", "run.js"), path.join(mainOutDir, "bin", "run.js"));
  copyFile(path.join(mainSrcDir, "bin", "polyinvoker.js"), path.join(mainOutDir, "bin", "polyinvoker.js"), 0o755);
  copyFile(path.join(mainSrcDir, "bin", "polyi.js"), path.join(mainOutDir, "bin", "polyi.js"), 0o755);
  copyFile(path.join(repoRoot, "README.md"), path.join(mainOutDir, "README.md"));
  copyFile(path.join(repoRoot, "LICENSE-MIT"), path.join(mainOutDir, "LICENSE-MIT"));
  copyFile(path.join(repoRoot, "LICENSE-APACHE"), path.join(mainOutDir, "LICENSE-APACHE"));

  console.log(
    `Staged npm packages for version ${opts.version}: polyinvoker + ${stagedPlatforms.length} platform package(s) in ${opts.outDir}`
  );
}

main();
