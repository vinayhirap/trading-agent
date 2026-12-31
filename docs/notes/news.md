# News page

## 31 Dec 2026
- Fixed: sentiment always neutral without vaderSentiment (in no requirements file); substring symbol matches
  ("it" tagged TCS/INFY/WIPRO); no publish time; undated headlines shown as new; no feed timeouts; dead
  Reuters/AP feeds; empty impact panel; empty page when nothing was under 2 hours old; totals counted from
  different lists.
- Sentiment is a finance keyword list (src/news/sentiment.py). Accuracy not measured.
- Not run against the live feeds (no network where this was written); the page lists sources that return nothing.
- Not done: FinBERT (needs torch, a large download); limiting the API route (web/main.py is shared).
