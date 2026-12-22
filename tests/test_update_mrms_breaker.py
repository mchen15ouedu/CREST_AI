"""A mirror that stops answering must not hold the updater for hours."""
import os
import sys
import urllib.error
from datetime import datetime

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts"))
um = pytest.importorskip("update_mrms")
T = datetime(2026, 12, 19)


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(um, "_net_fails", 0)

    def use(errors):
        it = iter(errors)

        def fake(url, timeout=None):
            seen.append(url)
            raise next(it)
        monkeypatch.setattr(um.urllib.request, "urlopen", fake)
        return seen
    return use


def _404():
    return urllib.error.HTTPError("u", 404, "Not Found", {}, None)


def test_stops_asking_after_consecutive_timeouts(calls):
    seen = calls([TimeoutError()] * 10)
    assert [um.produce(T) for _ in range(10)] == [None] * 10
    assert len(seen) == um.MAX_NET_FAILS


def test_404_means_the_mirror_answers(calls):
    errs = [TimeoutError(), TimeoutError(), _404()] * 3
    seen = calls(errs)
    for _ in errs:
        assert um.produce(T) is None
    assert len(seen) == len(errs)
