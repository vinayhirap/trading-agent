# Remove personal data from git history (run once, on your PC)

This rewrites every commit hash. Make the GitHub repo private first, then merge and push all work.
Old copies (forks, clones, GitHub caches) can still hold the data; ask GitHub Support to purge caches.

```powershell
# 1. Back up personal files from your working folder
cd D:\Project\trading-agent\trading-agent
New-Item -ItemType Directory -Force $HOME\trading-backup
Copy-Item .env, data\groww_holdings.json, data\paper_trades.json, data\learning_v2.json $HOME\trading-backup -ErrorAction SilentlyContinue

# 2. Rewrite a separate mirror clone (your working folder is not touched)
py -m pip install git-filter-repo
cd $HOME
git clone --mirror https://github.com/vinayhirap/trading-agent trading-agent-purge.git
cd trading-agent-purge.git
py -m git_filter_repo --invert-paths --path data/groww_holdings.json --path data/paper_trades.json --path pipeline_out.txt --path data/learning_v2.json
git remote add clean https://github.com/vinayhirap/trading-agent
git push --force clean --all
git push --force clean --tags

# 3. Replace the old clone. Never pull or push from it again: that restores the data.
cd D:\Project\trading-agent
Rename-Item trading-agent trading-agent-old
git clone https://github.com/vinayhirap/trading-agent
Copy-Item $HOME\trading-backup\.env trading-agent\
Copy-Item $HOME\trading-backup\*.json trading-agent\data\
```

Then recreate the virtual environment, and delete `trading-agent-old` once all works:

```powershell
cd trading-agent
py -3.13 -m venv venv
powershell -ExecutionPolicy Bypass -File .\win\setup.ps1
```
