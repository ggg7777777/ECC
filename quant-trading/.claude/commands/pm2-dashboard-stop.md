---
description: Stop the dashboard refresher (rebuilds runs/paper.html every 5 min).
---

Stop the dashboard refresher (rebuilds runs/paper.html every 5 min).

```bash
cd "$(git rev-parse --show-toplevel)/quant-trading" && pm2 stop qts-dashboard
```
