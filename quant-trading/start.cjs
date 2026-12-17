// PM2 wrapper for the Python services in ecosystem.config.cjs.
// Usage (from PM2): node start.cjs <python args...>, e.g. node start.cjs -m qts.cli paper ...
// Resolves the project virtualenv on Windows and POSIX, hides the console window on Windows,
// and forwards stop signals as SIGINT so the paper trader's shutdown() can persist open work.
const { spawn } = require('child_process');
const fs = require('fs');
const path = require('path');

const win = process.platform === 'win32';
const venvPython = path.join(__dirname, '.venv', win ? 'Scripts' : 'bin', win ? 'python.exe' : 'python');
const python = fs.existsSync(venvPython) ? venvPython : (win ? 'python' : 'python3');

fs.mkdirSync(path.join(__dirname, 'runs'), { recursive: true }); // dashboards are written and served here

const proc = spawn(python, process.argv.slice(2), {
  cwd: __dirname,
  stdio: 'inherit',
  windowsHide: true,
  env: { ...process.env, PYTHONUNBUFFERED: '1' },
});

for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => {
    if (!proc.killed) proc.kill(win ? undefined : 'SIGINT');
  });
}
proc.on('error', (err) => {
  console.error(`[start.cjs] cannot start ${python}: ${err.message}`);
  process.exit(1);
});
proc.on('close', (code) => process.exit(code === null ? 1 : code));
