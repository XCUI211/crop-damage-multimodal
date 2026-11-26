import numpy as np

from ..data.cohort import STAGES
from ..data.das import days_after_sowing
from ..data.sar import FIELDS as SAR_FIELDS, nearest_sar
from ..data.weather import build_sequences, summarize


def environment_tables(rows, raw, config):
    channels, length = config["sequence_channels"], config["sequence_length"]
    sequences, weather_report = build_sequences(rows, raw, channels, length)
    if weather_report["samples_with_missing_days"]:
        raise ValueError("Missing weather days in the selected channels see the weather report")
    summary, summary_names = summarize(sequences, channels, [tuple(s) for s in config["summary_specs"]])
    das, das_status, das_report = days_after_sowing(rows, raw)
    das = np.array(das, dtype=np.float64)
    das_table = np.stack([das, np.isnan(das).astype(np.float64)], axis=1)
    sar, sar_status, sar_report = nearest_sar(rows, raw)
    stage = np.eye(len(STAGES))[[STAGES.index(r["growth_stage"]) for r in rows]]
    tables = dict(summary=summary, das=das_table, sar=np.array(sar, dtype=np.float64), stage=stage)
    tables["summary_das_sar"] = np.concatenate([summary, das_table, tables["sar"]], axis=1)
    names = dict(summary=summary_names, das=["das_days", "das_invalid_indicator"], sar=list(SAR_FIELDS),
                 stage=[f"growth_stage_{s}" for s in STAGES])
    names["summary_das_sar"] = names["summary"] + names["das"] + names["sar"]
    report = dict(weather=weather_report, das=das_report, sar=sar_report, feature_names=names,
                  das_rule="Invalid DAS stays NaN with an indicator column and logistic models impute the fold training median",
                  stage_rule="Publisher manual growth stage one hot and analysed separately from environment")
    report["weather"].pop("missing")
    return sequences, tables, report
