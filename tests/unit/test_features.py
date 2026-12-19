"""FeatureStore tests against fakeredis — same code path as serving."""

from __future__ import annotations

from typing import Any

import pytest

from ml.features import FEATURE_NAMES, FeatureStore, compute_feature_matrix, feature_vector, txn_ts


def txn(**over: Any) -> dict[str, Any]:
    base = {
        "txn_id": "t1",
        "payer_id": "p1",
        "payee_id": "q1",
        "amount": 100.0,
        "timestamp": "2026-02-01T10:00:00Z",
        "device_id": "d1",
        "geo": "blr",
        "channel": "P2P",
        "is_new_payee": True,
    }
    base.update(over)
    return base


def test_cold_payer_defaults(store: FeatureStore) -> None:
    f = store.compute(txn())
    assert f["payer_txn_cnt_1m"] == 0
    assert f["amount_zscore"] == 0.0  # insufficient history
    assert f["device_changed"] == 0
    assert f["is_new_payee"] == 1.0
    assert f["payee_payer_cnt_1h"] == 0


def test_feature_names_complete(store: FeatureStore) -> None:
    f = store.compute(txn())
    assert set(f) == set(FEATURE_NAMES)
    v = feature_vector(f)
    assert len(v) == len(FEATURE_NAMES)
    assert all(isinstance(x, float) for x in v)


def test_velocity_counts_explode(store: FeatureStore) -> None:
    t0 = txn_ts(txn())
    for i in range(5):
        store.compute(txn(txn_id=f"b{i}", amount=50.0, timestamp=t0 + i))
    f = store.compute(txn(txn_id="b6", amount=50.0, timestamp=t0 + 6))
    assert f["payer_txn_cnt_1m"] == 5  # excludes self
    assert f["payer_txn_cnt_5m"] == 5
    assert f["payer_txn_cnt_1h"] == 5


def test_window_expiry(store: FeatureStore) -> None:
    t0 = txn_ts(txn())
    store.compute(txn(txn_id="old", timestamp=t0))
    f = store.compute(txn(txn_id="new", timestamp=t0 + 120))
    assert f["payer_txn_cnt_1m"] == 0
    assert f["payer_txn_cnt_1h"] == 1


def test_amount_zscore(store: FeatureStore) -> None:
    t0 = txn_ts(txn())
    for i in range(8):
        store.compute(txn(txn_id=f"s{i}", amount=100.0 + i, timestamp=t0 + i))
    f = store.compute(txn(txn_id="big", amount=5_000.0, timestamp=t0 + 9))
    assert f["amount_zscore"] > 5.0


def test_device_and_geo_change(store: FeatureStore) -> None:
    store.compute(txn(device_id="d1", geo="blr"))
    f = store.compute(txn(txn_id="t2", device_id="d2", geo="blr"))
    assert f["device_changed"] == 1.0
    assert f["geo_changed"] == 0.0
    f2 = store.compute(txn(txn_id="t3", device_id="d2", geo="del"))
    assert f2["geo_changed"] == 1.0
    assert f2["device_changed"] == 0.0


def test_payee_indegree_counts_distinct_payers(store: FeatureStore) -> None:
    t0 = txn_ts(txn())
    store.compute(txn(txn_id="m1", payer_id="pa", timestamp=t0))
    store.compute(txn(txn_id="m2", payer_id="pa", timestamp=t0 + 1))  # same payer
    f = store.compute(txn(txn_id="m3", payer_id="pb", timestamp=t0 + 2))
    assert f["payee_payer_cnt_1h"] == 1  # only "pa" so far


def test_channel_encoding(store: FeatureStore) -> None:
    f = store.compute(txn(channel="QR"))
    assert f["channel_idx"] == 1.0
    f2 = store.compute(txn(txn_id="x", channel="weird"))
    assert f2["channel_idx"] == 0.0


def test_night_flag(store: FeatureStore) -> None:
    f = store.compute(txn(timestamp="2026-02-01T03:30:00Z"))
    assert f["is_night"] == 1.0
    assert f["hour"] == 3.0


def test_compute_feature_matrix_sorted() -> None:
    rows = [
        txn(txn_id="a", timestamp="2026-02-01T10:05:00Z"),
        txn(txn_id="b", timestamp="2026-02-01T10:00:00Z"),
    ]
    import fakeredis

    out = compute_feature_matrix(rows, fakeredis.FakeStrictRedis())
    # replay is time-sorted, so the 10:05 txn sees the 10:00 one in its counts
    assert out[0]["payer_txn_cnt_1m"] == 0
    assert out[1]["payer_txn_cnt_1h"] == 1


def test_ttl_applied(store: FeatureStore) -> None:
    store.compute(txn())
    assert 86_300 < store.redis.ttl("rl:dev:p1") <= 86_400
    assert store.redis.ttl("rl:ustat:p1") > 86_300
    assert store.redis.ttl("rl:cnt:p1") > 0


@pytest.fixture()
def store(redis_client: Any) -> FeatureStore:
    return FeatureStore(redis_client)
