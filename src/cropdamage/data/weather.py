import math
from collections import Counter
from datetime import date, timedelta

import numpy as np

from .ancillary import AncillaryStore

CHANNELS = {
    "era5_temperature_mean_c": ("era5", "mean_2m_air_temperature", "ERA5 daily mean 2 m air temperature minus 273.15"),
    "era5_temperature_min_c": ("era5", "minimum_2m_air_temperature", "ERA5 daily minimum 2 m air temperature minus 273.15"),
    "era5_temperature_max_c": ("era5", "maximum_2m_air_temperature", "ERA5 daily maximum 2 m air temperature minus 273.15"),
    "era5_dewpoint_c": ("era5", "dewpoint_2m_temperature", "ERA5 daily 2 m dewpoint minus 273.15"),
    "era5_precipitation_mm": ("era5", "total_precipitation", "ERA5 daily total precipitation in metres times 1000"),
    "era5_derived_rh_pct": ("era5", None, "Daily RH estimate 100 exp(17.625 Td/(243.04+Td) minus 17.625 T/(243.04+T)) from ERA5 daily mean temperature and dewpoint in Celsius clipped to 0 through 100 and not an observed mean RH"),
    "tamsat_precipitation_mm": ("tamsat", "value", "TAMSAT daily rainfall value reported in mm per day by the publisher"),
    "arc_precipitation_mm": ("arc", "value", "ARC daily rainfall value reported in mm per day by the publisher"),
}
SUMMARIES = ("mean", "sum", "min", "max", "dry_days", "longest_dry_spell")
DRY_DAY_MM = 1.0


def derived_rh(temperature, dewpoint):
    if not (math.isfinite(temperature) and math.isfinite(dewpoint)):
        return math.nan, False
    value = 100 * math.exp(17.625 * dewpoint / (243.04 + dewpoint) - 17.625 * temperature / (243.04 + temperature))
    return min(100.0, max(0.0, value)), value < 0 or value > 100


def channel_value(record, channel, audit):
    source, band, _ = CHANNELS[channel]
    if channel == "era5_derived_rh_pct":
        value, clipped = derived_rh(record.get("mean_2m_air_temperature", math.nan),
                                    record.get("dewpoint_2m_temperature", math.nan))
        audit["era5_derived_rh_clipped_days"] += int(clipped)
        return value
    return record.get(band, math.nan)


def capture_day(row):
    return date.fromisoformat(row["date"][:10])


def build_sequences(rows, raw, channels, length=30):
    stores = {source: AncillaryStore(raw, source) for source in {CHANNELS[c][0] for c in channels}}
    audit, missing = Counter(), []
    values = np.full((len(rows), length, len(channels)), np.nan, dtype=np.float64)
    for i, row in enumerate(rows):
        day = capture_day(row)
        for t, lag in enumerate(range(length, 0, -1)):
            current = day - timedelta(days=lag)
            for c, channel in enumerate(channels):
                record = stores[CHANNELS[channel][0]].daily(row["farmer_unique_id"], row["site_id"]).get(current, {})
                values[i, t, c] = channel_value(record, channel, audit)
        for c, channel in enumerate(channels):
            valid = int(np.isfinite(values[i, :, c]).sum())
            if valid != length:
                missing.append(dict(sample_id=row["sample_id"], split=row["split"], channel=channel, valid_days=valid))
    for store in stores.values():
        audit.update(store.audit)
    report = dict(channels=list(channels), length=length,
                  order="Chronological from capture day minus length through capture day minus one",
                  capture_day_excluded=True, samples=len(rows), samples_with_missing_days=len({m["sample_id"] for m in missing}),
                  missing=missing, source_audit=dict(audit), imputation="None",
                  field_rules={c: CHANNELS[c][2] for c in channels})
    return values, report


def longest_run(mask):
    best = current = 0
    for flag in mask:
        current = current + 1 if flag else 0
        best = max(best, current)
    return best


def summarize(sequences, channels, specs):
    columns, names = [], []
    for channel, statistic, window in specs:
        if statistic not in SUMMARIES or window > sequences.shape[1]:
            raise ValueError(f"Unsupported summary {channel} {statistic} {window}")
        block = sequences[:, -window:, channels.index(channel)]
        if statistic in ("dry_days", "longest_dry_spell") and "precipitation" not in channel:
            raise ValueError("Dry day summaries require a precipitation channel")
        if statistic == "dry_days":
            column = (block <= DRY_DAY_MM).sum(axis=1)
        elif statistic == "longest_dry_spell":
            column = np.array([longest_run(r <= DRY_DAY_MM) for r in block])
        else:
            column = getattr(np, statistic)(block, axis=1)
        columns.append(column.astype(np.float64))
        names.append(f"{channel}_{statistic}_{window}d")
    return np.stack(columns, axis=1), names
