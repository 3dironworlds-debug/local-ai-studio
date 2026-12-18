import pytest
from backend import store, model_manager

@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path, monkeypatch):
    """Never write test chats or model settings into the user's live data."""
    data=tmp_path/'isolated-data'
    data.mkdir()
    monkeypatch.setattr(store,'DATA',data)
    monkeypatch.setattr(store,'DB',data/'studio.sqlite3')
    monkeypatch.setattr(model_manager,'CONFIG',data/'model_manager.json')
    store.initialize()
