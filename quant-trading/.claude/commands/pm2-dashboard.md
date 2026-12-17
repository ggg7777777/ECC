---
description: Start the dashboard refresher (rebuilds runs/paper.html every 5 min) and open its logs.
---

Start the dashboard refresher (rebuilds runs/paper.html every 5 min) and open its logs.

```bash
cd "$(git rev-parse --show-toplevel)/quant-trading" && pm2 start ecosystem.config.cjs --only qts-dashboard && start wt.exe -d "." pwsh -NoExit -c "pm2 logs qts-dashboard"
```
