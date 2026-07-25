from app.config import Settings, get_settings


def test_default_settings_are_sane():
    settings = Settings()
    assert settings.chunk_size_words > 0
    assert settings.embedding_model_name
    assert settings.ollama_host.startswith("http")


def test_get_settings_is_cached():
    assert get_settings() is get_settings()


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE_WORDS", "256")
    settings = Settings()
    assert settings.chunk_size_words == 256
