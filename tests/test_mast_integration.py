"""Opt-in public archive integration test."""

import os
from pathlib import Path

import pytest

from exogen.astronomy.data_loader import acquire_tess


@pytest.mark.skipif(os.getenv("EXOGEN_RUN_MAST_TEST") != "1", reason="requires live MAST access")
def test_wasp18_real_archive(tmp_path: Path) -> None:
    raw, sectors = acquire_tess("WASP-18", tmp_path, sector=2)
    assert raw.metadata.sector in sectors
    assert raw.metadata.target == "WASP-18"
    assert raw.metadata.flux_column == "PDCSAP_FLUX"
    assert raw.time.size > 0

