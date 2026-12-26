# Remove personal data from git history (run once, on your PC)

**Change any leaked password, TOTP secret and API key first: purging does not make them safe again.**

This rewrites every commit hash. Make the GitHub repo private first, then merge and push all work.
Stop `run.py` and `run_nsp.py` first, and close other chats' unmerged work.
Old copies (forks, clones, GitHub caches) can still hold the data; ask GitHub Support to purge caches.

```powershell
# 1. Back up personal files from your working folder
cd D:\Project\trading-agent\trading-agent
New-Item -ItemType Directory -Force $HOME\trading-backup
Copy-Item .env, data\groww_holdings.json, data\paper_trades.json, data\learning_v2.json $HOME\trading-backup -ErrorAction SilentlyContinue

# Secrets written inside source files: scrub the text too (patterns only, no values)
@'
regex:(ANGEL_(API_KEY|PASSWORD|TOTP_SECRET|CLIENT_ID|MPIN|SECRET_KEY)\s*=\s*)[A-Za-z0-9]{4,}==>\1REMOVED
regex:("ALPHA_VANTAGE_KEY",\s*")[A-Z0-9]{8,}==>\1REMOVED
regex:(AV_API_KEY\s*=\s*")[A-Z0-9]{8,}==>\1REMOVED
'@ | Set-Content -Encoding ascii $HOME\trading-replace.txt

# 2. Rewrite a separate mirror clone (your working folder is not touched)
py -m pip install git-filter-repo
cd $HOME
git clone --mirror https://github.com/vinayhirap/trading-agent trading-agent-purge.git
cd trading-agent-purge.git
py -m git_filter_repo --replace-text $HOME\trading-replace.txt --invert-paths --path data/groww_holdings.json --path data/paper_trades.json --path pipeline_out.txt --path data/learning_v2.json
git remote add clean https://github.com/vinayhirap/trading-agent
git push --force clean --all
git push --force clean --tags

# 3. Replace the old clone. Never pull or push from it again: that restores the data.
cd D:\Project\trading-agent
Rename-Item trading-agent trading-agent-old
git clone https://github.com/vinayhirap/trading-agent
# Everything git does not hold: .env, holdings, ledger, downloads, models, alert history.
# /XC /XN /XO copy only files the new clone does not have. Old logs are left behind: they held passwords.
robocopy trading-agent-old trading-agent /E /XC /XN /XO /XD .git venv .venv __pycache__ .pytest_cache logs
```

Then recreate the virtual environment, and delete `trading-agent-old`, `$HOME\trading-backup` and
`$HOME\trading-agent-purge.git` once all works:

```powershell
cd trading-agent
py -3.13 -m venv venv
powershell -ExecutionPolicy Bypass -File .\win\setup.ps1
```
