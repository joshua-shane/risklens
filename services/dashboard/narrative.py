"""LLM-drafted suspicious-activity narrative (stretch, feature-flagged).

Enabled only when RISKLENS_LLM_REPORT=true. Uses an OpenAI-compatible chat
endpoint from env (LLM_API_BASE / LLM_API_KEY); with no endpoint configured it
falls back to a deterministic template narrative so the feature is demoable
offline. The draft is advisory text for analysts — never part of the decision.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any


def flag_enabled() -> bool:
    return os.environ.get("RISKLENS_LLM_REPORT", "false").lower() == "true"


def template_narrative(txn: dict[str, Any], reasons: list[dict[str, Any]], decision: str) -> str:
    """Deterministic SAR-style draft built from the stored SHAP reasons."""
    lines = [
        f"On {txn.get('timestamp', 'n/a')}, payer {txn.get('payer_id')} attempted a "
        f"{txn.get('channel', 'UPI')} transfer of {txn.get('amount'):,.0f} to payee "
        f"{txn.get('payee_id')}. The system decision was {decision}."
    ]
    if reasons:
        lines.append("Leading risk factors identified by the model:")
        lines += [f"- {r['text']}" for r in reasons[:5]]
    lines.append(
        "Recommended action: analyst review of payer/payee history before any adverse action."
    )
    return "\n".join(lines)


def llm_narrative(txn: dict[str, Any], reasons: list[dict[str, Any]], decision: str) -> str | None:
    """Call an OpenAI-compatible endpoint if configured; None on any failure."""
    base, key = os.environ.get("LLM_API_BASE"), os.environ.get("LLM_API_KEY")
    if not base or not key:
        return None
    body = {
        "model": os.environ.get("LLM_MODEL", "gpt-4o-mini"),
        "messages": [
            {
                "role": "system",
                "content": (
                    "Draft concise suspicious-activity report narratives for fraud "
                    "analysts. Do not invent facts."
                ),
            },
            {
                "role": "user",
                "content": json.dumps({"txn": txn, "reasons": reasons, "decision": decision}),
            },
        ],
        "max_tokens": 400,
    }
    req = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:  # nosec - internal LLM gateway
            return json.load(resp)["choices"][0]["message"]["content"]
    except Exception:
        return None


def draft_report(txn: dict[str, Any], reasons: list[dict[str, Any]], decision: str) -> str | None:
    """Feature-flagged entrypoint used by the dashboard."""
    if not flag_enabled():
        return None
    return llm_narrative(txn, reasons, decision) or template_narrative(txn, reasons, decision)
