# Session notes: login

Branch `chat/login`. 26 Dec 2026. Linux, Python 3.12.

- All pages, APIs, docs and WebSockets need a password session (12 hours). First visit creates the password.
- Hash and signing key: `data/dashboard_auth.json` (ignored by git). Forgot it: delete the file.
- Logout ends every session. Five wrong passwords lock logins for 5 minutes (resets on restart).
- Also fixed (Medium): any website could open the price and signal WebSockets.
- Limits: plain HTTP on localhost only; does not protect files on the PC. Do not expose to a network.
- Shared files touched: `web/main.py`, `web/templates/base.html`, `.gitignore`.
