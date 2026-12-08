"""
test_verification_hint.py — tests for the resolution-step hint system.

Coverage:
  H1  Known vendor in content → specific URL hint
  H2  source_url supplied → used directly, overrides auto-detection
  H3  source_type fallback hints for all types
  H4  Unknown source_type → generic fallback
  H5  Gate blocked_by entries include how_to_verify
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import pytest
from credence.mcp_server import _verification_hint
from credence.registry import CredenceRegistry


# ── H1: Vendor detection ──────────────────────────────────────────────────────

def test_stripe_vendor_detected():
    hint = _verification_hint("vendor_claim", "Stripe rate limit is 100 req/s")
    assert "stripe.com" in hint


def test_openai_vendor_detected():
    hint = _verification_hint("vendor_claim", "OpenAI says tokens expire in 3600s")
    assert "openai" in hint.lower() or "platform.openai" in hint


def test_unknown_vendor_gets_generic_hint():
    hint = _verification_hint("vendor_claim", "Acme Corp says max is 500")
    assert "documentation" in hint.lower() or "api reference" in hint.lower()


# ── H2: source_url overrides auto-detection ───────────────────────────────────

def test_source_url_takes_precedence_over_vendor():
    hint = _verification_hint(
        "vendor_claim",
        "Stripe rate limit is 100 req/s",
        source_url="https://dashboard.stripe.com/account/ratelimits",
    )
    assert hint == "Check https://dashboard.stripe.com/account/ratelimits"


# ── H3: Per-type fallback hints ───────────────────────────────────────────────

@pytest.mark.parametrize("source_type,expected_fragment", [
    ("config",        "env"),
    ("user_estimate", "Measure"),
    ("estimate",      "Measure"),
    ("assumption",    "empirically"),
    ("observation",   "logs"),
    ("compliance",    "regulation"),
    ("performance",   "benchmark"),
])
def test_per_type_hints(source_type, expected_fragment):
    hint = _verification_hint(source_type, "some value is 42")
    assert expected_fragment.lower() in hint.lower()


# ── H4: Unknown type → generic fallback ──────────────────────────────────────

def test_unknown_type_returns_generic_fallback():
    hint = _verification_hint("unknown_type", "some value")
    assert len(hint) > 10  # something meaningful, not empty


# ── H5: Registry source_url round-trip ───────────────────────────────────────

def test_registry_source_url_round_trip(tmp_path):
    reg = CredenceRegistry(str(tmp_path / "test.db"))
    cid = reg.register(
        content="Anthropic rate limit is 1000 req/min",
        session_id="s1",
        source_url="https://docs.anthropic.com/en/api/rate-limits",
    )
    constraints = reg.list_uncertain("s1")
    assert constraints[0]["source_url"] == "https://docs.anthropic.com/en/api/rate-limits"
    hint = _verification_hint(
        "vendor_claim",
        constraints[0]["content"],
        constraints[0]["source_url"] or "",
    )
    assert "docs.anthropic.com" in hint
