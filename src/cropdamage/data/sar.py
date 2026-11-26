import math
from collections import Counter
from datetime import timedelta

from .ancillary import AncillaryStore, parse_day

MAX_AGE_DAYS = 12
FIELDS = ("sar_vv_db", "sar_vh_db", "sar_age_days")
FIELD_RULE = ("Most recent Sentinel 1 GRD date one to twelve days before capture with both VV and VH valid. Values are the "
              "publisher dB values. Conflicting same day values are excluded by the archive reader. No imputation")


def nearest_sar(rows, raw):
    store, values, statuses = AncillaryStore(raw, "sentinel"), [], []
    for row in rows:
        daily, day, found = store.daily(row["farmer_unique_id"], row["site_id"]), parse_day(row["date"]), None
        for age in range(1, MAX_AGE_DAYS + 1):
            bands = daily.get(day - timedelta(days=age), {})
            if "VV" in bands and "VH" in bands:
                found = (bands["VV"], bands["VH"], float(age))
                break
        values.append(found or (math.nan, math.nan, math.nan))
        statuses.append("valid" if found else "no_complete_observation_within_12d")
    report = dict(field_rule=FIELD_RULE, fields=list(FIELDS), samples=len(rows),
                  status_counts=dict(Counter(statuses)), source_audit=dict(store.audit))
    return values, statuses, report
