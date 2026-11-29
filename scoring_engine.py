import pandas as pd
import numpy as np
from typing import List, Dict, Any

DEFAULT_WEIGHTS = {
    "cost": 0.40,
    "lead_time": 0.25,
    "warranty": 0.20,
    "sla_uptime": 0.15
}

def normalize_series(series: pd.Series, lower_is_better: bool = True) -> pd.Series:
    """
    Min-Max scales series into [0, 1] range.
    Handles zero variance edge cases.
    """
    s_min = series.min()
    s_max = series.max()
    eps = 1e-6

    if np.isclose(s_min, s_max):
        return pd.Series(1.0, index=series.index)

    if lower_is_better:
        return (s_max - series) / (s_max - s_min + eps)
    else:
        return (series - s_min) / (s_max - s_min + eps)

def compute_vendor_tradeoffs(proposals: List[Dict[str, Any]], weights: Dict[str, float] = None) -> pd.DataFrame:
    if weights is None:
        weights = DEFAULT_WEIGHTS

    df = pd.DataFrame(proposals)

    # 1. Compute Normalized Sub-Scores
    df["norm_cost"] = normalize_series(df["quoted_unit_price"], lower_is_better=True)
    df["norm_lead_time"] = normalize_series(df["lead_time_days"], lower_is_better=True)
    df["norm_warranty"] = normalize_series(df["warranty_months"], lower_is_better=False)
    df["norm_sla"] = normalize_series(df["sla_uptime_pct"], lower_is_better=False)

    # 2. Compute Weighted Composite Score [0.0 - 1.0]
    df["composite_score"] = (
        (df["norm_cost"] * weights["cost"]) +
        (df["norm_lead_time"] * weights["lead_time"]) +
        (df["norm_warranty"] * weights["warranty"]) +
        (df["norm_sla"] * weights["sla_uptime"])
    ).round(4)

    # 3. Derive Operational Risk Index [0.0 - 1.0]
    # Inverts non-cost performance: low warranty / poor SLA / long lead time = high risk
    df["risk_score"] = (
        1.0 - ((df["norm_lead_time"] * 0.4) + (df["norm_warranty"] * 0.3) + (df["norm_sla"] * 0.3))
    ).round(4)

    # Rank proposals (Rank 1 = Top Recommended)
    df["rank"] = df["composite_score"].rank(ascending=False, method="min").astype(int)
    df.sort_values(by="rank", inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df

if __name__ == "__main__":
    # Test with realistic competing enterprise RFQ responses
    sample_rfq = [
        {
            "vendor_name": "Apex Tech Direct",
            "quoted_unit_price": 1450.0,
            "lead_time_days": 14,
            "warranty_months": 36,
            "sla_uptime_pct": 99.95
        },
        {
            "vendor_name": "Budget Hardware Solutions",
            "quoted_unit_price": 1180.0,
            "lead_time_days": 42,
            "warranty_months": 12,
            "sla_uptime_pct": 99.00
        },
        {
            "vendor_name": "Enterprise Premier Systems",
            "quoted_unit_price": 1580.0,
            "lead_time_days": 10,
            "warranty_months": 48,
            "sla_uptime_pct": 99.99
        }
    ]

    scored_df = compute_vendor_tradeoffs(sample_rfq)
    print("--- Vendor Cost-vs-Risk MCDA Output ---")
    cols_to_show = ["rank", "vendor_name", "quoted_unit_price", "lead_time_days", "warranty_months", "composite_score", "risk_score"]
    print(scored_df[cols_to_show].to_string(index=False))
    