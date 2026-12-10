"""Regressions for confirmation matching (audit, 9 Dec 2026).

Confirmation phrases were matched as substrings, so "limit is" contained "it is"
and "unverified" contained "verified". And the sentence that registered a claim
could also confirm it."""
from tests._mcp_compat import tool_fn
import pytest

from credence.attest import classify_confirmation, has_confirmation, is_confirmation_statement

CLAIM = [{"constraint_id": "c1", "content": "I think the rate limit is 50 req/min."}]


@pytest.mark.parametrize("text", [
    "The Stripe rate limit is 100 requests per minute.",
    "I never verified that the rate limit is 50 req/min.",
    "The rate limit is NOT 50 req/min.",
    "This is unconfirmed.",
    "The rate limit is 50 req/min, unverified.",
    "It hasn't been confirmed that the rate limit is 50 req/min.",
    "The rate limit is likely 50 req/min.",
    "Apparently the rate limit is 50 req/min.",
    "I suspect the rate limit is 50 req/min.",
    "It's 50, I hope.",
])
def test_not_a_confirmation(text):
    # Only confirmation statements ever reach classify_confirmation.
    assert not is_confirmation_statement(text)
    assert not has_confirmation(text)


@pytest.mark.parametrize("text", [
    "Actually the rate limit is 50 req/min.",
    "I checked: the rate limit is 50 req/min.",
    "Confirmed, the rate limit is 50 req/min.",
])
def test_real_confirmation_still_verifies(text):
    assert has_confirmation(text)
    assert [c["constraint_id"] for c in classify_confirmation(text, CLAIM)[0]] == ["c1"]


def test_claim_cannot_confirm_itself():
    own = "The Stripe rate limit is actually 100 requests per minute."
    claim = [{"constraint_id": "c2", "content": own}]
    assert has_confirmation(own)  # it does contain confirmation language ...
    assert classify_confirmation(own, claim) == ([], [])  # ... but not of itself


def test_later_confirmation_of_vendor_claim_verifies():
    claim = [{"constraint_id": "c2", "content": "Stripe says the rate limit is 100 requests per minute."}]
    hit, _ = classify_confirmation("I checked, the Stripe rate limit is 100 requests per minute.", claim)
    assert [c["constraint_id"] for c in hit] == ["c2"]


@pytest.mark.parametrize("text", [
    "Actually, the rate limit is not 50 req/min.",
    "I never actually verified the rate limit is 50 req/min.",
    "In fact the rate limit isn't 50 req/min.",
    "Actually the rate limit isn’t 50 req/min.",
])
def test_negated_confirmation_fails_closed(text):
    assert not has_confirmation(text)
    assert not is_confirmation_statement(text)


def test_prompt_before_claim_cannot_attest(tmp_path, monkeypatch):
    """The user's original message (captured before the claim existed) cannot
    verify the claim, even when the stored claim text is shorter or paraphrased."""
    import credence.mcp_server as ms
    from credence.registry import CredenceRegistry
    db = str(tmp_path / "reg.db")
    monkeypatch.setenv("CREDENCE_DB", db)
    monkeypatch.setattr(ms, "_registry", None, raising=False)
    monkeypatch.setattr(ms, "_scope_id", lambda: "scope-t")
    reg = CredenceRegistry(db)
    monkeypatch.setattr(ms, "_get_registry", lambda: reg)
    original = "Stripe says the rate limit is actually 100 requests per minute."
    reg.record_user_prompt(original, "scope-t")
    cid = reg.register("rate limit is 100 requests per minute", "s1")
    out = tool_fn(ms.credence_verify)(cid, "100", "s1", evidence=original)
    assert out.get("status") != "verified"
    assert not reg.get_constraint(cid)["verified"]
    # A later confirmation typed by the user does verify it.
    later = "I checked, the rate limit is 100 requests per minute."
    reg.record_user_prompt(later, "scope-t")
    out = tool_fn(ms.credence_verify)(cid, "100", "s1", evidence=later)
    assert out.get("status") == "verified"
