"""Credential hygiene for camera sources: masking for logs / UI / events, and `${VAR}` expansion at open time.

Policy (docs/EXTENSIONS_SPEC.md §5): a URL with literal credentials is never persisted, never logged and never
shown. To keep credentials across runs, write the source as `rtsp://${CAM_USER}:${CAM_PASS}@host/stream1` and put
the values in environment variables or `data/secrets.env` (config `secrets_env`). Placeholders are not secrets, so
masking keeps them and `has_credentials` does not count them.

    mask_url("rtsp://u:p@ss@host:554/x?pwd=1")   -> "rtsp://***@host:554/x?pwd=***"
    mask_text("could not open rtsp://u:p@h/x")    -> "could not open rtsp://***@h/x"
    expand_source("rtsp://${CAM_USER}:${CAM_PASS}@h/x")  -> the real URL (only ever handed to the capture)
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from .config import ROOT

# scheme://userinfo@ : userinfo is everything up to the LAST '@' before the first '?', '#' or whitespace, so a
# password containing '@' or '/' typed unencoded (rtsp://u:p@ss@host/x, rtsp://u:pa/ss@host/x) is masked whole.
# This errs on the side of masking: a rare path containing '@' (rtsp://h/a@b) is masked too, which is harmless.
_URL_CRED = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)([^\s?#]*@)")
# A password containing whitespace (rtsp://admin:pa ss@host/x): "user:" (no '/') then up to 64 chars to an '@'.
# A ":<digits>" port followed by '/', whitespace, '?', '#' or the end is not a password (rtsp://h:554/x ... a@b).
_URL_CRED_WS = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)([^\s/?#@:]+:(?!\d+(?:[/\s?#]|$))[^@\r\n?#]{0,64}?@)")
# Secret query parameters, matched on name stems: ...user / username, pass*, pwd, ...token, auth* / oauth*,
# ...key (api_key, access_key), ...secret, cred*, ...sig / signature (authbasic=, passphrase=, credential=, ...),
# ...session* / ...sessionid, ...ticket; plus short camera names matched whole (a stem would hit `group=`, `step=`):
# pw, p, u, usr, uid, login, pin.
_QS_NAME = (r"(?:\w*(?:user(?:name)?|pass\w*|pwd|token|auth\w*|key|secret|cred\w*|sig(?:nature)?|session\w*|ticket)"
            r"|pw|p|u|usr|uid|login|pin)")
_QS_NAME_RE = re.compile(rf"(?i)^{_QS_NAME}$")
_QS_CRED = re.compile(rf"(?i)([?&;]{_QS_NAME}=)([^&\s#]+)")
# Notifier secrets in free text (defence in depth: notify.py also scrubs the values it resolved itself):
#   telegram  .../bot<id>:<token>/...      -> .../bot***/...
#   webhooks  .../webhooks/<id>/<token>    -> .../webhooks/<id>/***   (Discord, and the same shape elsewhere)
#   headers   Authorization: Bearer <x>    -> Authorization: Bearer ***   (also Basic / Token / Digest, and a bare
#             "Bearer <x>" of 8+ token characters)
_BOT_TOKEN = re.compile(r"(?i)(/bot)(\d{3,}:[A-Za-z0-9_\-]{10,})")
_WEBHOOK = re.compile(r"(?i)(/webhooks/\d+/)([A-Za-z0-9_\-.]{8,})")
_AUTH_SCHEME = r"(?:basic|bearer|token|digest)"
_AUTH_HDR = re.compile(rf"(?i)\b(authorization[\"']?\s*[:=]\s*[\"']?(?:{_AUTH_SCHEME}\s+)?)"
                       rf"(?!{_AUTH_SCHEME}\b)(?!\*\*\*)([^\s\"',;]{{4,}})")
_BEARER = re.compile(r"(?i)\b(bearer\s+)(?!\*\*\*)([A-Za-z0-9._~+/\-]{8,}=*)")
# Bare secret assignments outside a URL query (a command line `--set http_token=x`, `password=x` in an error):
#   ...token= / password= / passwd= / pwd= / ...secret= / ...api_key= / apikey=, and an `X-Api-Key: x` header.
_BARE_CRED = re.compile(r"(?i)(?<![\w\-])((?:\w*(?:token|passw(?:or)?d|pwd|secret|api_?key)\s*=|x-api-key[\"']?\s*[:=])"
                        r"\s*[\"']?)([^\s&#\"',;]+)")
# `--set <key>=<value>` config overrides whose value is a secret (masked whole) or a source (mask_text).
_ARG_SECRET_KEY = re.compile(r"(?i)(token|pass|pwd|secret|key|auth|cred|sig)")
_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ONLY_PLACEHOLDERS = re.compile(r"^(?:\$\{[A-Za-z_][A-Za-z0-9_]*\}|:)*$")
MASK = "***"

# Default secrets file for expand_source() callers that have no Config at hand (Camera). The service runtime may
# point it at cfg.secrets_env.
DEFAULT_ENV_FILE: str = str(ROOT / "data" / "secrets.env")

log = logging.getLogger("faceengine.redact")


def _safe_userinfo(info: str) -> bool:
    """userinfo (without the trailing '@') that reveals nothing: already masked, or placeholders only."""
    return info == MASK or bool(_ONLY_PLACEHOLDERS.match(info))


def _safe_value(v: str) -> bool:
    return v == MASK or bool(_ONLY_PLACEHOLDERS.match(v))


def _sub_user(m: re.Match) -> str:
    info = m.group(2)[:-1]
    return m.group(0) if _safe_userinfo(info) else f"{m.group(1)}{MASK}@"


def _sub_qs(m: re.Match) -> str:
    return m.group(0) if _safe_value(m.group(2)) else f"{m.group(1)}{MASK}"


def mask_text(s) -> str:
    """Mask URL userinfo, secret query values, telegram bot tokens, webhook tokens and Authorization / Bearer
    credentials anywhere in free text (exception messages, log lines). Idempotent; `${VAR}` placeholders are kept;
    None -> ""."""
    if s is None:
        return ""
    s = str(s)
    if "@" in s:
        s = _URL_CRED.sub(_sub_user, s)
        s = _URL_CRED_WS.sub(_sub_user, s)
    if "=" in s:
        s = _QS_CRED.sub(_sub_qs, s)
    low = s.lower()
    if "=" in s or "api-key" in low:
        s = _BARE_CRED.sub(_sub_qs, s)
        low = s.lower()
    if "/bot" in low:
        s = _BOT_TOKEN.sub(_sub_qs, s)
    if "/webhooks/" in low:
        s = _WEBHOOK.sub(_sub_qs, s)
    if "authorization" in low:
        s = _AUTH_HDR.sub(_sub_qs, s)
    if "bearer" in low:
        s = _BEARER.sub(_sub_qs, s)
    return s


def mask_argv(argv) -> list[str]:
    """A command line as it may be logged: every argument through mask_text, and the value of a `--set key=value`
    / `--set=key=value` override masked whole when its key names a secret (http_token, *_key, *pass*, ...)."""
    out: list[str] = []
    after_set = False
    for a in argv or ():
        a = str(a)
        if after_set:
            out.append(_mask_override(a))
            after_set = False
            continue
        if a == "--set":
            out.append(a)
            after_set = True
        elif a.startswith("--set="):
            out.append("--set=" + _mask_override(a[6:]))
        else:
            out.append(mask_text(a))
    return out


def _mask_override(kv: str) -> str:
    k, eq, v = kv.partition("=")
    if eq and v and _ARG_SECRET_KEY.search(k) and not _safe_value(v):
        return f"{k}={MASK}"
    return mask_text(kv)


def mask_url(s) -> str:
    """A source as it may be shown or logged: "rtsp://***@host:554/x?pwd=***". Non-URLs (camera indices, file
    paths) are unchanged; idempotent; None -> ""."""
    return mask_text(s)


def has_credentials(s) -> bool:
    """True when `s` carries a literal secret (URL userinfo or a secret query value). `${VAR}` placeholders and
    already-masked parts do not count."""
    if not s:
        return False
    s = str(s)
    for rx in (_URL_CRED, _URL_CRED_WS):
        for m in rx.finditer(s):
            if not _safe_userinfo(m.group(2)[:-1]):
                return True
    for m in _QS_CRED.finditer(s):
        if not _safe_value(m.group(2)):
            return True
    return False


def is_secret_param(name) -> bool:
    """True when a query parameter NAME is one whose value mask_url() hides (pwd, token, authbasic, api_key, ...)."""
    return bool(name) and bool(_QS_NAME_RE.match(str(name)))


def is_safe_value(v) -> bool:
    """True when a value reveals nothing: already masked, or `${VAR}` placeholders only."""
    return _safe_value(str(v))


def unmask(masked: str, candidates) -> str | None:
    """The candidate whose mask_url() equals `masked` (a masked prefill resubmitted from the UI), else None."""
    if masked is None:
        return None
    for c in candidates or ():
        if c and mask_url(c) == masked:
            return str(c)
    return None


def _read_env_file(path: str | os.PathLike | None) -> dict[str, str]:
    """KEY=VALUE lines ('#' comments, optional 'export ', optional quotes). Values are never logged."""
    out: dict[str, str] = {}
    if not path:
        return out
    p = Path(path)
    try:
        if not p.is_file():
            return out
        text = p.read_text(encoding="utf-8-sig")
    except OSError as e:
        log.warning("could not read secrets file %s: %s", p, type(e).__name__)
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        k, eq, v = line.partition("=")
        if not eq:
            continue
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        if k:
            out[k] = v
    return out


def expand_source(s, env_file: str | os.PathLike | None = None) -> str:
    """Replace `${NAME}` with os.environ[NAME], else the value from the secrets file (read on every call, so an
    edit needs no restart). An unknown name is left as-is: the open then fails with a masked message. The result
    holds real credentials: hand it to the capture only, never log or store it."""
    if s is None:
        return ""
    s = str(s)
    if "${" not in s:
        return s
    file_vals: dict[str, str] | None = None

    def sub(m: re.Match) -> str:
        nonlocal file_vals
        name = m.group(1)
        if name in os.environ:
            return os.environ[name]
        if file_vals is None:
            file_vals = _read_env_file(env_file if env_file is not None else DEFAULT_ENV_FILE)
        return file_vals.get(name, m.group(0))

    return _PLACEHOLDER.sub(sub, s)


class RedactingFormatter(logging.Formatter):
    """Masks the fully formatted record: the message, its args and any traceback."""

    def format(self, record: logging.LogRecord) -> str:
        return mask_text(super().format(record))
