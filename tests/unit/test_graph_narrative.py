"""Tests for the NetworkX mule-ring features and the flagged SAR narrative."""

from __future__ import annotations

from ml.features import txn_ts
from ml.graph import augment_transactions, build_graph, mule_scores, shared_device_clusters
from services.dashboard.narrative import draft_report, flag_enabled


def _ring_txns() -> list[dict]:
    t0 = 1_770_000_000.0
    rows = []
    for i in range(8):
        rows.append(
            {
                "txn_id": f"g{i}",
                "payer_id": f"p{i}",
                "payee_id": "mule",
                "amount": 9_000,
                "timestamp": t0 + i * 10,
                "device_id": "shared_dev" if i % 2 else f"dev{i}",
                "channel": "P2P",
            }
        )
    rows.append(
        {
            "txn_id": "s",
            "payer_id": "solo",
            "payee_id": "normal_shop",
            "amount": 200,
            "timestamp": t0 + 5,
            "device_id": "devS",
            "channel": "QR",
        }
    )
    return rows


def test_graph_window_prunes_old() -> None:
    rows = _ring_txns()
    g = build_graph(rows, now=txn_ts(rows[-1]) + 7200, window_s=3600)
    assert g.number_of_edges() == 0 or all(d["weight"] == 0 for _, _, d in g.edges(data=True))


def test_mule_scores_and_clusters() -> None:
    g = build_graph(_ring_txns())
    scores = mule_scores(g)
    assert "payee:mule" in scores and scores["payee:mule"] == 1.0
    assert "payee:normal_shop" not in scores
    clusters = shared_device_clusters(g)
    assert any(len(c) >= 4 for c in clusters)  # shared device links payers


def test_augment_transactions_adds_features() -> None:
    out = augment_transactions(_ring_txns())
    mule_rows = [r for r in out if r["payee_id"] == "mule"]
    assert all(r["payee_mule_score"] > 0 for r in mule_rows)
    assert any(r["payer_in_ring"] == 1.0 for r in mule_rows)
    assert out[-1]["payee_mule_score"] == 0.0


def test_narrative_flag_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv("RISKLENS_LLM_REPORT", raising=False)
    assert not flag_enabled()
    assert draft_report({"amount": 1}, [], "BLOCK") is None


def test_template_narrative(monkeypatch) -> None:
    monkeypatch.setenv("RISKLENS_LLM_REPORT", "true")
    text = draft_report(
        {
            "timestamp": "2026-04-01",
            "payer_id": "p1",
            "channel": "P2P",
            "amount": 45000,
            "payee_id": "q1",
        },
        [
            {"text": "Amount is 8x higher than this user's average"},
            {"text": "First-ever payment to this payee"},
        ],
        "REVIEW",
    )
    assert text and "8x higher" in text and "REVIEW" in text
