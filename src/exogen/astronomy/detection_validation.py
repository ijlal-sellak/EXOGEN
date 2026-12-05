"""Post-detection comparison against the NASA Exoplanet Archive TAP service."""

from datetime import datetime, timezone
from math import isfinite
from typing import Literal
from urllib.parse import urlencode

import requests

from .detection_models import Candidate
from .models import Record

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


class Benchmark(Record):
    status: Literal["compared", "pending", "skipped"]
    planet: str
    reference_url: str | None = None
    retrieval_date: str | None = None
    period_reference: str | None = None
    detected_period_days: float | None = None
    published_period_days: float | None = None
    absolute_error_days: float | None = None
    absolute_error_seconds: float | None = None
    relative_error_percent: float | None = None
    reason: str | None = None


def compare_reference(candidate: Candidate | None, planet: str, *, skip: bool = False) -> Benchmark:
    """Fetch a published catalog value only after the caller has completed detection."""
    if skip or candidate is None:
        return Benchmark(status="skipped", planet=planet,
                         reason="Validation disabled." if skip else "No candidate passed screening.")
    quoted = planet.replace("'", "''")
    query = f"select pl_orbper,pl_orbper_reflink from pscomppars where pl_name='{quoted}'"
    reference_url = f"{TAP_URL}?{urlencode({'query': query, 'format': 'json'})}"
    try:
        response = requests.get(reference_url, timeout=(8, 20))
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list) or len(rows) != 1:
            raise ValueError("Archive did not return a unique planet record.")
        row = rows[0]
        published = float(row["pl_orbper"])
        if not isfinite(published) or published <= 0:
            raise ValueError("Archive period is missing or invalid.")
    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        return Benchmark(status="pending", planet=planet, reference_url=reference_url,
                         detected_period_days=candidate.period_days, reason=str(exc))
    error = abs(candidate.period_days - published)
    return Benchmark(
        status="compared", planet=planet, reference_url=reference_url,
        retrieval_date=datetime.now(timezone.utc).date().isoformat(),
        period_reference=row.get("pl_orbper_reflink"),
        detected_period_days=candidate.period_days, published_period_days=published,
        absolute_error_days=error, absolute_error_seconds=error * 86400,
        relative_error_percent=100 * error / published,
    )

