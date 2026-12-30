# Signal record session notes (branch chat/signal-record)
29 Dec 2026. Fixed: signals were only scored when a new one was recorded (High); scored at the current price instead of
the 5th trading day (High); unreadable store was reset and overwritten, and writers could overwrite each other (High);
dollar futures could score rupee entries (High); repeats counted as separate signals (Medium); EV card assumed 1:1.5,
calculator input reset every minute, unescaped values (Medium). Added: average move, profit factor, confidence check,
waiting list. Raw records are never deleted.
Open: web/main.py (shared) still sends the unused `ev`, `recent`, `pending`; accuracy is before charges; MCX signals have
no rupee price history here so stay waiting; weights learned from outcomes are not read by anything.
