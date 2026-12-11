const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { Arch } = require('builder-util');

const root = path.join(__dirname, '..');
const lock = require('../package-lock.json');
const binding = lock.packages['node_modules/transcribe-cpp'];

// npm only installs native optional dependencies for its host by default.
// Install the target's locked packages separately when cross-packaging.
module.exports = ({ arch, electronPlatformName: platform }) => {
  const cpu = Arch[arch];
  const prefix = `@transcribe-cpp/${platform}-${cpu}-`;
  const nativePackage = Object.keys(binding.optionalDependencies).find((name) => name.startsWith(prefix));
  if (!nativePackage) return;

  const packages = [nativePackage, `@koromix/koffi-${platform}-${cpu}`];
  const missing = packages.filter((name) => {
    const manifest = path.join(root, 'node_modules', name, 'package.json');
    const expectedVersion = lock.packages[`node_modules/${name}`].version;
    return !fs.existsSync(manifest) || JSON.parse(fs.readFileSync(manifest, 'utf8')).version !== expectedVersion;
  });
  if (missing.length === 0) return;

  const staging = fs.mkdtempSync(path.join(os.tmpdir(), 'transcriber-packaging-'));
  try {
    for (const file of ['package.json', 'package-lock.json']) {
      fs.copyFileSync(path.join(root, file), path.join(staging, file));
    }
    const args = ['ci', '--omit=dev', '--ignore-scripts', '--no-audit', '--no-fund', `--os=${platform}`, `--cpu=${cpu}`];
    const npmPath = process.env.npm_execpath;
    if (npmPath) {
      execFileSync(process.execPath, [npmPath, ...args], { cwd: staging, stdio: 'inherit' });
    } else {
      execFileSync('npm', args, { cwd: staging, stdio: 'inherit', shell: process.platform === 'win32' });
    }
    for (const name of missing) {
      fs.cpSync(path.join(staging, 'node_modules', name), path.join(root, 'node_modules', name), { recursive: true });
    }
  } finally {
    fs.rmSync(staging, { recursive: true, force: true });
  }
};
