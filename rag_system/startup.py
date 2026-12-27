"""Keep Gradio's startup self-check on the loopback interface."""
from contextlib import contextmanager
import os


@contextmanager
def local_startup():
    # Lowercase takes precedence on Unix. Windows treats both spellings alike.
    key = "no_proxy" if "no_proxy" in os.environ else "NO_PROXY"
    previous = os.environ.get(key)
    hosts = {item.strip().lower() for item in (previous or "").split(",")}
    missing = [host for host in ("127.0.0.1", "localhost", "::1") if host not in hosts]
    if "*" in hosts or not missing:
        yield
        return

    # Even NO_PROXY alone can mask Windows system proxy settings in urllib.
    # Restore the original environment before serving normal user requests.
    os.environ[key] = ",".join(filter(None, [previous, *missing]))
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
