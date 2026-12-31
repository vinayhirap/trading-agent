import pytest

from web import auth


@pytest.fixture(autouse=True)
def logged_in_by_default(request, tmp_path, monkeypatch):
    """Keep tests off the real password file; only the login tests exercise the login."""
    monkeypatch.setattr(auth, "AUTH_PATH", tmp_path / "dashboard_auth.json")
    if "test_login" not in request.node.nodeid:
        monkeypatch.setattr(auth, "logged_in", lambda token: True)


@pytest.fixture(autouse=True)
def no_real_telegram(tmp_path, monkeypatch):
    """The owner's .env holds a real bot token: no test may ever send a message."""
    import requests
    from src.alerts import dedupe
    real = requests.post

    def post(url, *args, **kwargs):
        if "api.telegram.org" in url:
            raise requests.ConnectTimeout("telegram is blocked in tests")
        return real(url, *args, **kwargs)

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(dedupe, "DB_PATH", tmp_path / "sent.db")


@pytest.fixture(autouse=True)
def default_alert_switches(tmp_path, monkeypatch):
    """Tests start with every switch at its default, whatever the owner has turned off."""
    from src.alerts import daily_summary
    monkeypatch.setattr(daily_summary, "_PREFS_FILE", tmp_path / "notification_prefs.json")
