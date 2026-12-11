#!/usr/bin/env node

const fs = require('fs');
const path = require('path');
const { spawnSync } = require('child_process');
const { transcribeCpp } = require('../deps.json');

const executable = process.argv[2];
const worker = process.argv[3];
if (!executable || !worker) {
  process.stderr.write('Usage: node scripts/smoke-packaged-worker.js <electron-executable> <worker-path>\n');
  process.exit(1);
}

for (const file of [executable, worker]) {
  if (!fs.existsSync(file)) {
    process.stderr.write(`Packaged worker smoke file is missing: ${file}\n`);
    process.exit(1);
  }
}

const unpackedRoot = path.resolve(path.dirname(worker), '..');
const nativeRelative = process.platform === 'win32'
  ? ['node_modules', '@transcribe-cpp', 'win32-x64-cpu-vulkan', 'transcribe.dll']
  : ['node_modules', '@transcribe-cpp', 'linux-x64-cpu-vulkan', 'libtranscribe.so'];
const nativeLibrary = path.join(unpackedRoot, ...nativeRelative);
if (!fs.existsSync(nativeLibrary)) {
  process.stderr.write(`Packaged native library is missing: ${nativeLibrary}\n`);
  process.exit(1);
}

const result = spawnSync(executable, [worker], {
  input: '{"id":"runtime","op":"probe-runtime"}\n{"id":"shutdown","op":"shutdown"}\n',
  encoding: 'utf8',
  timeout: 15000,
  env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
});
if (result.status !== 0) {
  process.stderr.write(result.stderr || `Packaged worker failed: ${result.error?.message || result.signal || result.status}\n`);
  process.exit(1);
}
try {
  const replies = result.stdout.trim().split('\n').map((line) => JSON.parse(line));
  const native = replies.find(({ id }) => id === 'runtime');
  const shutdown = replies.find(({ id }) => id === 'shutdown');
  if (!native?.ok) throw new Error(native?.error?.message || 'Missing runtime probe reply');
  if (native.result?.version !== transcribeCpp.version) {
    throw new Error(`Expected native version ${transcribeCpp.version}, got ${native.result?.version}`);
  }
  const loadedPath = fs.realpathSync(native.result.libraryPath);
  if (path.relative(fs.realpathSync(nativeLibrary), loadedPath) !== '') {
    throw new Error(`Worker loaded ${loadedPath} instead of the packaged library`);
  }
  if (!shutdown?.ok || !shutdown.result?.shutdown) throw new Error('Worker did not acknowledge shutdown');
} catch (error) {
  process.stderr.write(`Packaged worker smoke failed: ${error.message}\n`);
  process.exit(1);
}
process.stdout.write(`Packaged transcribe.cpp ${transcribeCpp.version} loaded and shut down\n`);
