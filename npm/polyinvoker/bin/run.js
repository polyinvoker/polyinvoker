"use strict";

const { spawn } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const PLATFORM_PACKAGES = {
  "darwin-arm64": "@polyinvoker/cli-darwin-arm64",
  "darwin-x64": "@polyinvoker/cli-darwin-x64",
  "linux-x64": "@polyinvoker/cli-linux-x64",
  "linux-arm64": "@polyinvoker/cli-linux-arm64",
  "win32-x64": "@polyinvoker/cli-win32-x64",
};

function resolveBinaryPath() {
  const envOverride = process.env.POLYINVOKER_BINARY_PATH;
  if (envOverride && envOverride.trim().length > 0) {
    if (!fs.existsSync(envOverride)) {
      console.error(
        `[polyinvoker] POLYINVOKER_BINARY_PATH points to a missing file: ${envOverride}`
      );
      process.exit(1);
    }
    return envOverride;
  }

  const key = `${process.platform}-${process.arch}`;
  const pkgName = PLATFORM_PACKAGES[key];
  if (!pkgName) {
    console.error(
      `[polyinvoker] Unsupported platform/architecture '${key}'.\n` +
        `Supported prebuilt npm targets: ${Object.keys(PLATFORM_PACKAGES).join(", ")}.\n` +
        `Install from source with Rust >= 1.90: cargo install --git https://github.com/polyinvoker/polyinvoker polyinvoker-cli`
    );
    process.exit(1);
  }

  const exeName = process.platform === "win32" ? "polyinvoker.exe" : "polyinvoker";
  let pkgJsonPath;
  try {
    pkgJsonPath = require.resolve(`${pkgName}/package.json`);
  } catch (_) {
    console.error(
      `[polyinvoker] Platform binary package '${pkgName}' is not installed.\n` +
        `This usually happens if npm/pnpm was invoked with '--omit=optional' or on an unsupported libc (e.g. musl).\n` +
        `Reinstall without omitting optional dependencies, download a binary from https://github.com/polyinvoker/polyinvoker/releases,\n` +
        `or install from source: cargo install --git https://github.com/polyinvoker/polyinvoker polyinvoker-cli`
    );
    process.exit(1);
  }

  const binPath = path.join(path.dirname(pkgJsonPath), "bin", exeName);
  if (!fs.existsSync(binPath)) {
    console.error(
      `[polyinvoker] Expected native binary missing inside '${pkgName}': ${binPath}`
    );
    process.exit(1);
  }
  return binPath;
}

function run() {
  const binPath = resolveBinaryPath();
  const child = spawn(binPath, process.argv.slice(2), {
    stdio: "inherit",
    windowsHide: false,
  });

  for (const sig of ["SIGINT", "SIGTERM", "SIGHUP"]) {
    process.on(sig, () => {
      if (!child.killed) {
        try {
          child.kill(sig);
        } catch (_) {
          // Child already exited
        }
      }
    });
  }

  child.on("error", (err) => {
    console.error(`[polyinvoker] Failed to launch '${binPath}': ${err.message}`);
    process.exit(1);
  });

  child.on("exit", (code, signal) => {
    if (signal) {
      process.kill(process.pid, signal);
    } else {
      process.exit(code ?? 1);
    }
  });
}

module.exports = { run, resolveBinaryPath, PLATFORM_PACKAGES };
