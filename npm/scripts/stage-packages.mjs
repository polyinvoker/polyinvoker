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

const REPO_SLUG = "polyinvoker/polyinvoker";

function parseArgs(argv) {
  const opts = {
    version: null,
    gitRef: null,
    binariesDir: null,
    outDir: path.join(repoRoot, "dist", "npm"),
    allowPartial: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--version") opts.version = argv[++i];
    else if (arg === "--git-ref") opts.gitRef = argv[++i];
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
  if (!opts.gitRef) {
    opts.gitRef = `v${opts.version}`;
  }
  if (!opts.binariesDir) {
    throw new Error("Missing required --binaries-dir <dir>");
  }
  return opts;
}

function isRelativeTarget(rawUrl) {
  const u = rawUrl.trim();
  if (!u || u.startsWith("#") || u.startsWith("/") || u.startsWith("//")) return false;
  return !/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(u);
}

function rewriteRelativeTarget(rawTarget, { isImage, gitRef, rootDir }) {
  // Separate optional markdown link title (e.g. `path/to/file.png "Title"`).
  const trimmed = rawTarget.trim();
  const wsIdx = trimmed.search(/\s/);
  const urlPart = wsIdx === -1 ? trimmed : trimmed.slice(0, wsIdx);
  const titlePart = wsIdx === -1 ? "" : trimmed.slice(wsIdx);

  if (!isRelativeTarget(urlPart)) {
    return rawTarget;
  }

  const suffixIdx = urlPart.search(/[?#]/);
  const pathRaw = suffixIdx === -1 ? urlPart : urlPart.slice(0, suffixIdx);
  const suffix = suffixIdx === -1 ? "" : urlPart.slice(suffixIdx);
  const cleanPath = pathRaw.replace(/^\.\//, "").replace(/\/+$/, "");
  if (!cleanPath) {
    return rawTarget;
  }

  const absPath = path.join(rootDir, cleanPath);
  if (isImage) {
    if (!fs.existsSync(absPath)) {
      throw new Error(`README image target does not exist in repo root: ${cleanPath}`);
    }
    return `https://cdn.jsdelivr.net/gh/${REPO_SLUG}@${gitRef}/${cleanPath}${suffix}${titlePart}`;
  }

  const kind = fs.existsSync(absPath) && fs.statSync(absPath).isDirectory() ? "tree" : "blob";
  return `https://github.com/${REPO_SLUG}/${kind}/${gitRef}/${cleanPath}${suffix}${titlePart}`;
}

function rewriteHtmlTagAttr(tag, attrName, opts) {
  const re = new RegExp(`(\\b${attrName}\\s*=\\s*)(["'])([^"']+)(\\2)`, "i");
  return tag.replace(re, (_, prefix, quote, val) => {
    const rewritten = rewriteRelativeTarget(val, opts);
    return `${prefix}${quote}${rewritten}${quote}`;
  });
}

function rewriteMarkdownLine(line, { gitRef, rootDir }) {
  let out = "";
  const stack = [];
  let i = 0;

  while (i < line.length) {
    const ch = line[i];

    // Preserve inline code spans verbatim (e.g. `` `[foo](bar)` ``), while still
    // keeping outer link labels like `` [`examples/kits/`](examples/kits/README.md) `` active.
    if (ch === "`") {
      let tickCount = 0;
      while (i + tickCount < line.length && line[i + tickCount] === "`") {
        tickCount++;
      }
      const fence = "`".repeat(tickCount);
      const closeIdx = line.indexOf(fence, i + tickCount);
      if (closeIdx !== -1) {
        out += line.slice(i, closeIdx + tickCount);
        i = closeIdx + tickCount;
        continue;
      }
      out += fence;
      i += tickCount;
      continue;
    }

    // Rewrite relative HTML <img src="..."> and <a href="..."> tags.
    if (ch === "<") {
      const rest = line.slice(i);
      const imgMatch = rest.match(/^<img\b[^>]*>/i);
      if (imgMatch) {
        out += rewriteHtmlTagAttr(imgMatch[0], "src", { isImage: true, gitRef, rootDir });
        i += imgMatch[0].length;
        continue;
      }
      const aMatch = rest.match(/^<a\b[^>]*>/i);
      if (aMatch) {
        out += rewriteHtmlTagAttr(aMatch[0], "href", { isImage: false, gitRef, rootDir });
        i += aMatch[0].length;
        continue;
      }
    }

    if (ch === "!" && line[i + 1] === "[") {
      stack.push({ isImage: true });
      out += "![";
      i += 2;
      continue;
    }

    if (ch === "[") {
      stack.push({ isImage: false });
      out += "[";
      i += 1;
      continue;
    }

    if (ch === "]" && stack.length > 0) {
      const top = stack.pop();
      if (line[i + 1] === "(") {
        // Scan balanced parentheses for the markdown link/image destination.
        let depth = 1;
        let j = i + 2;
        while (j < line.length && depth > 0) {
          if (line[j] === "\\") {
            j += 2;
            continue;
          }
          if (line[j] === "(") depth++;
          else if (line[j] === ")") depth--;
          if (depth > 0) j++;
        }
        if (depth === 0) {
          const rawTarget = line.slice(i + 2, j);
          const rewritten = rewriteRelativeTarget(rawTarget, {
            isImage: top.isImage,
            gitRef,
            rootDir,
          });
          out += `](${rewritten})`;
          i = j + 1;
          continue;
        }
      }
      out += "]";
      i += 1;
      continue;
    }

    out += ch;
    i += 1;
  }

  return out;
}

function rewriteReadmeForNpm(readmeText, { gitRef, rootDir }) {
  const lines = readmeText.split(/\r?\n/);
  const out = [];
  let inFence = false;
  let fenceChar = "";
  let fenceLen = 0;

  for (const line of lines) {
    const fenceMatch = line.match(/^\s*(`{3,}|~{3,})/);
    if (fenceMatch) {
      const seq = fenceMatch[1];
      if (!inFence) {
        inFence = true;
        fenceChar = seq[0];
        fenceLen = seq.length;
      } else if (seq[0] === fenceChar && seq.length >= fenceLen && line.trim().replaceAll(fenceChar, "") === "") {
        inFence = false;
      }
      out.push(line);
      continue;
    }

    if (inFence) {
      out.push(line);
    } else {
      out.push(rewriteMarkdownLine(line, { gitRef, rootDir }));
    }
  }

  return out.join("\n");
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
  const rawReadme = fs.readFileSync(path.join(repoRoot, "README.md"), "utf8");
  const npmReadme = rewriteReadmeForNpm(rawReadme, { gitRef: opts.gitRef, rootDir: repoRoot });
  fs.writeFileSync(path.join(mainOutDir, "README.md"), npmReadme);
  copyFile(path.join(repoRoot, "LICENSE-MIT"), path.join(mainOutDir, "LICENSE-MIT"));
  copyFile(path.join(repoRoot, "LICENSE-APACHE"), path.join(mainOutDir, "LICENSE-APACHE"));

  console.log(
    `Staged npm packages for version ${opts.version}: polyinvoker + ${stagedPlatforms.length} platform package(s) in ${opts.outDir}`
  );
}

main();
