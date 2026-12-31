"""Select the weight binding path without changing the caller's API."""

import os


def template_cache_enabled() -> bool:
    value = os.environ.get("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED", "1")
    if value not in ("0", "1"):
        raise ValueError("MC_RESHARD_TRANSFER_TEMPLATE_CACHE_ENABLED must be 0 or 1")
    return value == "1"
