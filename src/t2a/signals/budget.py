"""API spend ledger and budget gates (rule 4: estimate first, stop before the cap)."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    """Append-only record of real API spend, computed from returned token usage."""

    def __init__(self, path: Path):
        self.path = path

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def spent(self, prefix: str | None = None) -> float:
        """Total spend, or only entries whose label starts with `prefix` (e.g. "llm_teacher:")."""
        return sum(e["usd"] for e in self.entries() if prefix is None or e["label"].startswith(prefix))

    def record(self, label: str, usd: float, **info) -> None:
        if usd <= 0:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"utc": datetime.now(UTC).isoformat(timespec="seconds"),
                 "label": label, "usd": round(usd, 6), **info}
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")


def check_budget(estimate: float, spent: float, run_cap: float, total_cap: float,
                 reserve: float = 0.0) -> None:
    if estimate > run_cap:
        raise BudgetExceeded(f"estimated ${estimate:.2f} exceeds this run's cap ${run_cap:.2f}")
    if spent + estimate > total_cap - reserve:
        raise BudgetExceeded(
            f"spent ${spent:.2f} + estimated ${estimate:.2f} exceeds the total cap "
            f"${total_cap:.2f}" + (f" minus the ${reserve:.2f} reserve" if reserve else ""))


def run_limits(max_usd: float, reserve_teacher: float, *, spends_teacher_reserve: bool,
               respect_teacher_reserve: bool = True, teacher_spent: float = 0.0,
               spent_this_run: float = 0.0) -> tuple[float, float]:
    """(run cap, reserve to keep out of the total cap) for one gate check.

    Benchmark variants may not spend into the teacher reserve: total cap minus reserve.
    The teacher variant spends ONLY the reserve: its cap is the reserve minus what earlier
    teacher runs already spent (read from the ledger, which already includes this run's
    recorded calls, so `spent_this_run` is not subtracted again).
    """
    if spends_teacher_reserve:
        return max(0.0, min(max_usd, reserve_teacher) - teacher_spent), 0.0
    return max_usd - spent_this_run, reserve_teacher if respect_teacher_reserve else 0.0
