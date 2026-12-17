// PM2 services for the XAU/USD system. Start: pm2 start ecosystem.config.cjs && pm2 save
// Python runs through start.cjs (virtualenv lookup, hidden window on Windows, clean stop).
// The interpreter is the Node binary running PM2 (C:/Program Files/nodejs/node.exe on a default
// Windows install), so the same file works on Windows, macOS and Linux.
const node = process.execPath;

module.exports = {
  apps: [
    {
      // Paper trading: real Dukascopy data, simulated fills, no orders sent anywhere.
      name: 'qts-paper',
      cwd: __dirname,
      script: 'start.cjs',
      args: '-m qts.cli -v paper --source dukascopy --use-active --db qts.sqlite --poll 300',
      interpreter: node,
      autorestart: true,
      restart_delay: 60000, // a crash loop must not hammer Dukascopy's rate limit
      max_restarts: 10,
      kill_timeout: 15000, // time for shutdown() to store trades waiting for post-exit bars
      env: { PYTHONUNBUFFERED: '1' },
    },
    {
      // Rebuilds runs/paper.html from the paper run every 5 minutes.
      name: 'qts-dashboard',
      cwd: __dirname,
      script: 'start.cjs',
      args: '-m qts.cli dashboard --source paper --every 300 --db qts.sqlite --out runs/paper.html',
      interpreter: node,
      autorestart: true,
      restart_delay: 10000,
      env: { PYTHONUNBUFFERED: '1' },
    },
    {
      // Serves runs/ (paper.html, latest/dashboard.html) on localhost only.
      name: 'qts-web-8000',
      cwd: __dirname,
      script: 'start.cjs',
      args: '-m http.server 8000 --bind 127.0.0.1 --directory runs',
      interpreter: node,
      autorestart: true,
      restart_delay: 5000,
      env: { PYTHONUNBUFFERED: '1' },
    },
  ],
};
