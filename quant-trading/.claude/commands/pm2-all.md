---
description: Start all XAU/USD services (paper trader, dashboard refresher, web on 8000) and open the PM2 monitor.
---

Start all XAU/USD services (paper trader, dashboard refresher, web on 8000) and open the PM2 monitor.

```bash
cd "$(git rev-parse --show-toplevel)/quant-trading" && pm2 start ecosystem.config.cjs && start wt.exe -d "." pwsh -NoExit -c "pm2 monit"
```
