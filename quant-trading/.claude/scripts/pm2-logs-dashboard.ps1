Set-Location (Join-Path (git rev-parse --show-toplevel) "quant-trading")
pm2 logs qts-dashboard
