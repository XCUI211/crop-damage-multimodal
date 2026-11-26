import json
import math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from zipfile import ZipFile

PRODUCTS = {
    "era5": dict(product="ERA5", suffix="ERA5", banded=True),
    "tamsat": dict(product="TAMSAT", suffix="TAMSAT", banded=False),
    "arc": dict(product="ARC", suffix="ARC", banded=False),
    "sentinel": dict(product="COPERNICUS/S1_GRD", suffix="S2_R", banded=True),
}
ERA5_UNITS = {
    "mean_2m_air_temperature": ("K", "C"), "minimum_2m_air_temperature": ("K", "C"),
    "maximum_2m_air_temperature": ("K", "C"), "dewpoint_2m_temperature": ("K", "C"),
    "total_precipitation": ("m", "mm"), "mean_sea_level_pressure": ("Pa", "hPa"),
    "surface_pressure": ("Pa", "hPa"), "u_component_of_wind_10m": ("m/s", "m/s"),
    "v_component_of_wind_10m": ("m/s", "m/s"),
}
UNBANDED = "value"


def archive_path(raw, source, farmer, site):
    return Path(raw) / "ancillary_data" / source / f"{farmer}_{site}_{PRODUCTS[source]['suffix']}.zip"


def parse_day(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def numeric(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def convert_era5(band, value):
    unit = ERA5_UNITS[band][0]
    if unit == "K":
        return value - 273.15
    if unit == "m":
        return value * 1000.0
    if unit == "Pa":
        return value / 100.0
    return value


def read_archive(path, source, farmer, site, audit):
    spec = PRODUCTS[source]
    with ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith(".json")]
        if len(members) != 1:
            raise ValueError(f"Expected one JSON member in {path}")
        records = json.loads(archive.read(members[0]))
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {path}")
    values, counts = defaultdict(set), Counter()
    for record in records:
        if str(record.get("farmer_unique_id")) != farmer or str(record.get("site_id")) != site:
            raise ValueError(f"Farmer or site mismatch inside {path}")
        if record.get("product") != spec["product"]:
            raise ValueError(f"Unexpected product inside {path}")
        band = record.get("band") if spec["banded"] else UNBANDED
        if source == "era5" and band not in ERA5_UNITS:
            audit[f"{source}_unsupported_band_records"] += 1
            continue
        day, value = parse_day(record.get("date")), numeric(record.get("value"))
        if day is None or value is None:
            audit[f"{source}_invalid_date_or_value_records"] += 1
            continue
        values[(day, band)].add(convert_era5(band, value) if source == "era5" else value)
        counts[(day, band)] += 1
    daily = defaultdict(dict)
    for (day, band), candidates in values.items():
        if len(candidates) != 1:
            audit[f"{source}_conflicting_daily_values_excluded"] += 1
            continue
        daily[day][band] = next(iter(candidates))
        audit[f"{source}_identical_duplicates_collapsed"] += counts[(day, band)] - 1
    audit[f"{source}_records_read"] += len(records)
    return dict(daily)


class AncillaryStore:
    def __init__(self, raw, source):
        self.raw, self.source, self.cache, self.audit = Path(raw), source, {}, Counter()

    def daily(self, farmer, site):
        key = (str(farmer), str(site))
        if key not in self.cache:
            path = archive_path(self.raw, self.source, *key)
            if not path.is_file():
                self.audit[f"{self.source}_missing_archives"] += 1
                self.cache[key] = {}
            else:
                self.cache[key] = read_archive(path, self.source, *key, self.audit)
        return self.cache[key]
