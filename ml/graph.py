"""Mule-ring graph features (stretch) — NetworkX over a sliding window.

Adds payee fan-in and device-sharing metrics that per-entity rolling counts
cannot see: many *distinct* payers funneling into one payee through a few
devices is the classic mule pattern.
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from ml.features import txn_ts

DEFAULT_WINDOW_S = 3600.0


def build_graph(
    txns: list[dict[str, Any]], now: float | None = None, window_s: float = DEFAULT_WINDOW_S
) -> nx.DiGraph:
    """Payer -> payee transaction graph plus device-sharing edges for the window."""
    now = now if now is not None else max((txn_ts(t) for t in txns), default=0.0)
    g: nx.DiGraph = nx.DiGraph()
    for t in txns:
        if now - txn_ts(t) > window_s:
            continue
        payer, payee = f"payer:{t['payer_id']}", f"payee:{t['payee_id']}"
        edge = g.get_edge_data(payer, payee) or {"weight": 0, "amount": 0.0}
        g.add_edge(
            payer, payee, weight=edge["weight"] + 1, amount=edge["amount"] + float(t["amount"])
        )
        dev = f"device:{t['device_id']}"
        g.add_node(dev, kind="device")
        g.add_edge(dev, payer, kind="uses")
    return g


def mule_scores(g: nx.DiGraph, min_fanin: int = 4) -> dict[str, float]:
    """Per-payee fan-in score: distinct payers x avg txn amount, normalised."""
    scores: dict[str, float] = {}
    for node in g.nodes:
        if not node.startswith("payee:"):
            continue
        payers = [u for u, _ in g.in_edges(node) if u.startswith("payer:")]
        if len(payers) < min_fanin:
            continue
        total = sum(g[u][node]["amount"] for u in payers)
        scores[node] = len(payers) * (total / len(payers))
    if scores:
        top = max(scores.values())
        scores = {k: v / top for k, v in scores.items()}
    return scores


def shared_device_clusters(g: nx.DiGraph) -> list[set[str]]:
    """Payer groups connected through common devices (sybil rings)."""
    und = g.to_undirected()
    payers = [n for n in g.nodes if n.startswith("payer:")]
    clusters: list[set[str]] = []
    seen: set[str] = set()
    for p in payers:
        if p in seen:
            continue
        comp = {n for n in nx.node_connected_component(und, p) if n.startswith("payer:")}
        if len(comp) > 1:
            clusters.append(comp)
        seen |= comp
    return clusters


def augment_transactions(txns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach graph features (payee fan-in, ring membership) to each transaction."""
    g = build_graph(txns)
    mules = mule_scores(g)
    ring_payers = {p for cluster in shared_device_clusters(g) for p in cluster}
    out = []
    for t in txns:
        rec = dict(t)
        key = f"payee:{t['payee_id']}"
        rec["payee_mule_score"] = mules.get(key, 0.0)
        rec["payer_in_ring"] = float(f"payer:{t['payer_id']}" in ring_payers)
        out.append(rec)
    return out
