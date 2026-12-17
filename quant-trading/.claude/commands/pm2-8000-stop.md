---
description: Stop the dashboard web server (`http://127.0.0.1:8000/paper.html`).
---

Stop the dashboard web server (`http://127.0.0.1:8000/paper.html`).

```bash
cd "$(git rev-parse --show-toplevel)/quant-trading" && pm2 stop qts-web-8000
```
