import pytest

from broker.broker import Broker
from broker.config import BrokerConfig
from broker.store import Store


@pytest.fixture
def make_broker():
    created = []

    def _make(**kw):
        cfg = BrokerConfig(**kw)
        b = Broker(Store(":memory:"), cfg)
        created.append(b)
        return b

    yield _make
    for b in created:
        b.store.close()
