"""Stable identifiers for OMG metadata; never rely on Python hash()."""
from __future__ import annotations
import hashlib
import json
from decimal import Decimal, InvalidOperation
from urllib.parse import parse_qs, urlparse


def source_id(value: str) -> str:
    parsed = urlparse(str(value).strip())
    host = (parsed.hostname or '').lower()
    if host in {'youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com'} and parsed.path.rstrip('/') == '/watch':
        ids = parse_qs(parsed.query).get('v', [])
        return ids[0].strip() if len(ids) == 1 else ''
    if host in {'youtu.be', 'www.youtu.be'}:
        parts = parsed.path.strip('/').split('/')
        return parts[0] if len(parts) == 1 else ''
    return ''


def decimal_text(value: str) -> str:
    try:
        number = Decimal(str(value).strip())
    except InvalidOperation as exc:
        raise ValueError(f'Invalid decimal: {value!r}') from exc
    if not number.is_finite():
        raise ValueError(f'Nonfinite decimal: {value!r}')
    # Preserve all source precision rather than silently rounding timestamps.
    return format(number, 'f')


def sample_id(parts: list[str]) -> str:
    data = json.dumps(parts, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()
