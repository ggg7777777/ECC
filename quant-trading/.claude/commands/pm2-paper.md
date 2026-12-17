---
description: Start the paper trader (real data, simulated fills) and open its logs.
---

Start the paper trader (real data, simulated fills) and open its logs.

```bash
cd "$(git rev-parse --show-toplevel)/quant-trading" && pm2 start ecosystem.config.cjs --only qts-paper && start wt.exe -d "." pwsh -NoExit -c "pm2 logs qts-paper"
```
