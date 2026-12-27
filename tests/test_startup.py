import os
from urllib.request import getproxies_environment

import pytest

from rag_system.startup import local_startup


@pytest.mark.parametrize("key,original", [
    ("NO_PROXY", None),
    ("NO_PROXY", ""),
    ("NO_PROXY", "intranet.example, LOCALHOST"),
    ("no_proxy", "intranet.example,127.0.0.1"),
    ("NO_PROXY", "*"),
])
def test_startup_bypass_is_temporary(monkeypatch, key, original):
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    if original is not None:
        monkeypatch.setenv(key, original)
    proxy = "http://127.0.0.1:8888"
    monkeypatch.setenv("HTTP_PROXY", proxy)
    monkeypatch.setenv("HTTPS_PROXY", proxy)
    with local_startup():
        value = getproxies_environment()["no"]
        if original == "*":
            assert value == "*"
        else:
            hosts = [host.strip().lower() for host in value.split(",")]
            for host in ("127.0.0.1", "localhost", "::1"):
                assert hosts.count(host) == 1
            if original:
                assert "intranet.example" in hosts
        assert os.environ["HTTP_PROXY"] == os.environ["HTTPS_PROXY"] == proxy
    assert os.environ.get(key) == original
    assert getproxies_environment().get("no") == (original or None)


def test_failed_startup_restores_proxy_exceptions(monkeypatch):
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", "intranet.example")
    with pytest.raises(RuntimeError, match="failed"):
        with local_startup():
            raise RuntimeError("failed")
    assert os.environ["NO_PROXY"] == "intranet.example"
