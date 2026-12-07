"""Validate and resolve stellar targets without exposing the research engine."""

from functools import lru_cache
import re

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.utils.data import conf
from pydantic import BaseModel, Field

DEFAULT_TIC = 100100827
TIC = re.compile(r"(?:TIC\s*)?(\d{1,12})", re.IGNORECASE)


class Target(BaseModel):
    name: str
    tic: int | None = None
    ra: float = Field(ge=0, lt=360)
    dec: float = Field(ge=-90, le=90)
    source: str
    source_url: str


def validate_target(value: str) -> str:
    value = value.strip()
    match = TIC.fullmatch(value)
    if match and int(match[1]) > 0:
        return f"TIC {int(match[1])}"
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .+'()-]{0,79}", value)
            or value.isdecimal() or value.upper().startswith("TIC ") or value.upper() == "TIC"):
        raise ValueError("Enter an astronomical name or positive TIC identifier.")
    return value


def is_demo(value: str) -> bool:
    return re.sub(r"[ -]", "", value).casefold() in {"wasp18", "wasp18b", f"tic{DEFAULT_TIC}"}


@lru_cache(maxsize=128)
def resolve_target(value: str) -> Target:
    value = validate_target(value)
    if is_demo(value):
        return Target(name="WASP-18", tic=DEFAULT_TIC, ra=24.3544617, dec=-45.67779,
                      source="STScI JWST proposal 1541 (SIMBAD, J2000)",
                      source_url="https://www.stsci.edu/jwst-program-info/download/jwst/pdf/1541/")
    match = TIC.fullmatch(value)
    if match:
        import requests
        import json

        query = {"service": "Mast.Catalogs.Filtered.Tic", "format": "json", "pagesize": 2, "page": 1,
                 "params": {"columns": "ID,ra,dec", "filters": [{"paramName": "ID", "values": [match[1]]}]}}
        response = requests.post("https://mast.stsci.edu/api/v0/invoke",
                                 data={"request": json.dumps(query)}, timeout=(5, 12))
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "COMPLETE":
            raise RuntimeError("TIC service did not complete the query.")
        rows = payload["data"]
        if len(rows) != 1 or int(rows[0]["ID"]) != int(match[1]):
            raise LookupError("TIC target not found.")
        return Target(name=value, tic=int(match[1]), ra=rows[0]["ra"], dec=rows[0]["dec"],
                      source="MAST TESS Input Catalog", source_url="https://mast.stsci.edu/")
    with conf.set_temp("remote_timeout", 8):
        coordinate = SkyCoord.from_name(value, cache=False).icrs
    return Target(name=value, ra=coordinate.ra.to_value(u.deg), dec=coordinate.dec.to_value(u.deg),
                  source="CDS Sesame (ICRS)", source_url="https://cdsweb.u-strasbg.fr/cgi-bin/Sesame")
