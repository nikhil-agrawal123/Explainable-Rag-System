import pytest

from app.core.config import settings
from app.utils.llm import check_ollama


@pytest.mark.skipif(not settings.OLLAMA_HOST, reason="OLLAMA_HOST not configured")
def test_ollama_host_reachable():
    """Verify the configured OLLAMA_HOST is reachable via TCP."""
    check_ollama()
