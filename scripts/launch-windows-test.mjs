import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const releaseDir = path.join(root, 'release');
const args = process.argv.slice(2);
const useUnpacked = args[0] === '--unpacked';
const appArgs = useUnpacked ? args.slice(1) : args;

function fail(message) {
  console.error(message);
  process.exit(1);
}

function packagedExe() {
  if (useUnpacked) {
    return path.join(releaseDir, 'win-unpacked', 'Model Max 3-D.exe');
  }
  if (!fs.existsSync(releaseDir)) return null;
  const candidates = fs
    .readdirSync(releaseDir)
    .filter((name) => /^ModelMax3D-.*-win-x64\.exe$/i.test(name))
    .map((name) => {
      const fullPath = path.join(releaseDir, name);
      return { fullPath, mtime: fs.statSync(fullPath).mtimeMs };
    })
    .sort((a, b) => b.mtime - a.mtime);
  return candidates[0]?.fullPath ?? null;
}

if (process.platform !== 'win32') {
  fail('The packaged test launcher only runs on Windows.');
}

const exe = packagedExe();
if (!exe || !fs.existsSync(exe)) {
  fail('The packaged app was not found. Run "npm run package:win" first.');
}

console.log(`Launching packaged app: ${exe}`);
const child = spawn(exe, appArgs, {
  cwd: releaseDir,
  detached: true,
  stdio: 'ignore',
});
child.on('error', (error) => {
  console.error(`Could not launch the packaged app: ${error.message}`);
  process.exitCode = 1;
});
child.unref();
