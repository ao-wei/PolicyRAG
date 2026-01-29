from __future__ import annotations

import hashlib


def sha1_10(file_bytes: bytes) -> str:
    return hashlib.sha1(file_bytes).hexdigest()[:10]
