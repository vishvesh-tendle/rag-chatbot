"""Token verification: what is accepted, and the ways a token can be wrong or forged."""
import time

import pytest

pytest.importorskip("jwt")
import jwt  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.security import jwt_auth  # noqa: E402
from app.security.jwt_auth import AuthError, AuthUnavailable, verify_token  # noqa: E402

USER = "11111111-2222-3333-4444-555555555555"


def test_a_valid_token_identifies_the_user(signer):
    ident = verify_token(signer.token(USER.upper()))
    assert ident.user_id == USER and ident.email == "someone@example.test"


@pytest.mark.parametrize("overrides", [
    {"exp": int(time.time()) - 3600},             # expired
    {"nbf": int(time.time()) + 3600},             # not valid yet
    {"aud": "someone-else"},                      # for another service
    {"iss": "https://evil.example/auth/v1"},      # from another issuer
    {"sub": None},                                # no subject
    {"sub": "not-a-uuid"},
    {"exp": None},                                # never expires
    {"role": "anon"},                             # the public anon key
    {"role": "service_role"},
    {"is_anonymous": True},                       # anonymous sign-in
], ids=lambda o: next(iter(o)) + "=" + str(next(iter(o.values())))[:12])
def test_tokens_with_wrong_claims_are_refused(signer, overrides):
    with pytest.raises(AuthError):
        verify_token(signer.token(USER, **overrides))


def test_expiry_allows_only_a_little_clock_skew(signer):
    assert verify_token(signer.token(USER, exp=int(time.time()) - 5)).user_id == USER   # within 10 s leeway
    with pytest.raises(AuthError):
        verify_token(signer.token(USER, exp=int(time.time()) - 60))


def test_a_token_signed_with_another_key_is_refused(signer):
    from cryptography.hazmat.primitives.asymmetric import ec

    forged = signer.make(signer.claims(USER), key=ec.generate_private_key(ec.SECP256R1()))
    with pytest.raises(AuthError):
        verify_token(forged)


def test_a_tampered_payload_is_refused(signer):
    import base64
    import json

    head, body, sig = signer.token(USER).split(".")
    claims = json.loads(base64.urlsafe_b64decode(body + "=="))
    claims["sub"] = "99999999-9999-9999-9999-999999999999"
    evil = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    with pytest.raises(AuthError):
        verify_token(f"{head}.{evil}.{sig}")


def test_the_none_algorithm_is_refused(signer):
    token = jwt.encode(signer.claims(USER), key=None, algorithm="none", headers={"kid": signer.kid})
    with pytest.raises(AuthError, match="not accepted"):
        verify_token(token)


def test_key_confusion_with_the_public_key_as_a_shared_secret_is_refused(signer):
    # Classic attack: sign with HS256 using the public key's text as the secret. PyJWT itself
    # refuses to build such a token, so it is assembled by hand.
    import base64
    import hashlib
    import hmac
    import json

    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    secret = signer.private_key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)

    def b64(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=")

    signing_input = b64({"alg": "HS256", "typ": "JWT", "kid": signer.kid}) + b"." + b64(signer.claims(USER))
    signature = base64.urlsafe_b64encode(hmac.new(secret, signing_input, hashlib.sha256).digest()).rstrip(b"=")
    with pytest.raises(AuthError, match="not accepted"):
        verify_token((signing_input + b"." + signature).decode())


@pytest.mark.parametrize("token", ["", "abc", "a.b.c", "x" * 5000, "Bearer abc"])
def test_garbage_is_refused(signer, token):
    with pytest.raises(AuthError):
        verify_token(token)


def test_a_token_with_no_key_id_is_refused(signer):
    token = jwt.encode(signer.claims(USER), signer.private_key, algorithm="ES256")  # no kid header
    with pytest.raises(AuthError, match="key id"):
        verify_token(token)


def test_keys_are_cached_between_requests(signer):
    for _ in range(5):
        verify_token(signer.token(USER))
    assert signer.fetches == 1


def test_random_key_ids_cannot_make_the_server_refetch_keys_repeatedly(signer):
    verify_token(signer.token(USER))
    for i in range(20):
        with pytest.raises(AuthError):
            verify_token(signer.make(signer.claims(USER), headers={"kid": f"random-{i}"}))
    assert signer.fetches == 1


def test_a_rotated_key_is_picked_up_after_the_refetch_interval(signer, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric import ec

    verify_token(signer.token(USER))
    new_key = ec.generate_private_key(ec.SECP256R1())
    new_jwk = {**jwt.algorithms.ECAlgorithm.to_jwk(new_key.public_key(), as_dict=True), "kid": "rotated", "alg": "ES256"}
    signer.jwks = {"keys": [signer.jwk, new_jwk]}
    token = jwt.encode(signer.claims(USER), new_key, algorithm="ES256", headers={"kid": "rotated"})
    with pytest.raises(AuthError):          # too soon after the last fetch
        verify_token(token)
    monkeypatch.setattr(jwt_auth, "MIN_REFETCH_SECONDS", 0)
    assert verify_token(token).user_id == USER


def test_an_unreachable_key_set_is_a_503_not_a_401(signer, monkeypatch):
    def down(url):
        raise OSError("connection refused")

    monkeypatch.setattr(jwt_auth, "fetch_jwks", down)
    jwt_auth.reset_key_cache()
    with pytest.raises(AuthUnavailable):
        verify_token(signer.token(USER))


def test_keys_already_cached_keep_working_if_the_key_set_goes_down(signer, monkeypatch):
    verify_token(signer.token(USER))
    monkeypatch.setattr(jwt_auth, "MIN_REFETCH_SECONDS", 0)
    monkeypatch.setattr(jwt_auth, "KEYS_TTL_SECONDS", 0)  # force a refresh attempt

    def down(url):
        raise OSError("down")

    monkeypatch.setattr(jwt_auth, "fetch_jwks", down)
    assert verify_token(signer.token(USER)).user_id == USER


def test_without_a_configured_project_nothing_is_accepted(signer, monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "")
    get_settings.cache_clear()
    with pytest.raises(AuthUnavailable):
        verify_token(signer.token(USER))


def test_key_set_urls_must_be_https_except_for_a_local_server():
    with pytest.raises(AuthUnavailable):
        jwt_auth.fetch_jwks("http://evil.example/jwks.json")
    with pytest.raises(AuthUnavailable):
        jwt_auth.fetch_jwks("file:///etc/passwd")
