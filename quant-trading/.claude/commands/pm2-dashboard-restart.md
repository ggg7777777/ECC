---
description: Restart the dashboard refresher (rebuilds runs/paper.html every 5 min).
---

Restart the dashboard refresher (rebuilds runs/paper.html every 5 min).

```bash
cd "$(git rev-parse --show-toplevel)/quant-trading" && pm2 restart qts-dashboard
```
