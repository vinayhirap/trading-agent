#!/usr/bin/env python3
"""
AI Trading Agent — FastAPI Dashboard
Run: python run.py
Access: http://localhost:8010
API Docs: http://localhost:8010/docs
"""
import sys
from pathlib import Path

# Ensure project root is in path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import socket

import uvicorn

PORT = 8010


def already_running(port: int = PORT) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


if __name__ == "__main__":
    # checked first, so a second copy never starts its background jobs
    if already_running():
        print(f"Port {PORT} is in use: the app is probably already running in another window.\n"
              f"Open http://localhost:{PORT}, or stop the old copy with this PowerShell command:\n"
              f"  Get-NetTCPConnection -LocalPort {PORT} -State Listen | "
              "ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }")
        sys.exit(1)
    print("""
╔══════════════════════════════════════════════════════╗
║  AI Trading Agent — FastAPI v3                       ║
║                                                      ║
║  Dashboard: http://localhost:8010                    ║
║  API Docs:  http://localhost:8010/docs               ║
╚══════════════════════════════════════════════════════╝
    """)
    from src import research_auto
    research_auto.start()
    uvicorn.run("web.main:app", host="127.0.0.1", port=PORT,
                reload=False, log_level="info",
                ws_ping_interval=20, ws_ping_timeout=20)
