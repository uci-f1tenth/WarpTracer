import pytest

from warptracer import settings


@pytest.fixture(autouse=True)
def no_settings_file(tmp_path, monkeypatch):
    """Tests run as if there were no warptracer.toml, whatever the checkout holds."""
    monkeypatch.setattr(settings, "DEFAULT_FILE", tmp_path / "absent.toml")
