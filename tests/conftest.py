import pytest

from web import auth


@pytest.fixture(autouse=True)
def logged_in_by_default(request, tmp_path, monkeypatch):
    """Keep tests off the real password file; only the login tests exercise the login."""
    monkeypatch.setattr(auth, "AUTH_PATH", tmp_path / "dashboard_auth.json")
    if "test_login" not in request.node.nodeid:
        monkeypatch.setattr(auth, "logged_in", lambda token: True)
