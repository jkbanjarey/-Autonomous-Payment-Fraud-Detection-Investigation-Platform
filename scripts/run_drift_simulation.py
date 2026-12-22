"""Run the four planned drift scenarios (R1 baseline, R2 amount, R3 velocity, R4 fraud pattern)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.models import DriftEvent
from database.session import init_db, session_scope
from sentinelpay_core.config import get_settings
from services.monitoring.drift_detector import analyze_drift, simulate_drift_scenario


def main() -> None:
    settings = get_settings()
    ref_path = settings.reports_dir / "reference_window.csv"
    if not ref_path.exists():
        raise FileNotFoundError("reference_window.csv not found. Run scripts/train_and_register.py first.")

    init_db()
    ref_df = pd.read_csv(ref_path)
    summary: dict[str, dict] = {}
    with session_scope() as session:
        for scenario in ("R1", "R2", "R3", "R4"):
            cur_df = simulate_drift_scenario(ref_df, scenario)
            res = analyze_drift(ref_df, cur_df, scenario=scenario, window_label=f"sim_{scenario}")
            summary[scenario] = res
            for ev in res["events"]:
                if ev["severity"] in ("WARNING", "CRITICAL"):
                    session.add(
                        DriftEvent(
                            event_id=ev["event_id"],
                            scenario=ev["scenario"],
                            feature=ev["feature"],
                            metric_name=ev["metric_name"],
                            statistic=ev["statistic"],
                            p_value=ev.get("p_value"),
                            adjusted_p_value=ev.get("adjusted_p_value"),
                            threshold=ev["threshold"],
                            severity=ev["severity"],
                            window_label=ev["window_label"],
                            sample_size=ev["sample_size"],
                            details=ev.get("details", {}),
                        )
                    )

    out_path = settings.reports_dir / "drift_simulation_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    compact = {
        sc: {
            "status": d["status"],
            "warnings": d["warning_count"],
            "critical": d["critical_count"],
        }
        for sc, d in summary.items()
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
