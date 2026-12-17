# CLAUDE.md: quant-trading (XAU/USD)

Python package `qts`. Tests: `.venv/bin/pytest -q`. Docs: `README.md`, `docs/`.
Results on synthetic data are never market results. Live trading is not implemented.

## PM2 Services

| Port | Name | Type |
|------|------|------|
| — | qts-paper | Python: paper trader (Dukascopy data, simulated fills) |
| — | qts-dashboard | Python: rebuilds `runs/paper.html` every 5 min |
| 8000 | qts-web-8000 | Python `http.server` on 127.0.0.1, serves `runs/` |

Python runs through `start.cjs` (virtualenv lookup, hidden window on Windows, clean stop).
The paper trader saves pending trades on stop and ignores repeated stop signals.

**Terminal Commands:**

```bash
pm2 start ecosystem.config.cjs   # First time
pm2 start all                    # After first time
pm2 stop all / pm2 restart all
pm2 start qts-paper / pm2 stop qts-paper
pm2 logs / pm2 status / pm2 monit
pm2 save                         # Save process list
pm2 resurrect                    # Restore saved list
```
