"""Session signing secret."""


def test_empty_auth_secret_file_is_replaced(tmp_path, monkeypatch):
    from app.api import auth

    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
    fake_module = tmp_path / "app" / "api" / "auth.py"
    secret_file = tmp_path / "data" / "settings" / "auth_secret"
    secret_file.parent.mkdir(parents=True)
    secret_file.write_text("")
    monkeypatch.setattr(auth, "__file__", str(fake_module))
    secret = auth._auth_secret()
    assert len(secret) >= auth.MIN_SECRET_LENGTH
    assert secret_file.read_text() == secret
    assert auth._auth_secret() == secret  # kept on the next start
