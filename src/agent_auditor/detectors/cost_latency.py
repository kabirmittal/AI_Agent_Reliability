"""Cost and latency anomaly detector.

Flags individual steps that are statistical outliers in token spend, dollar
cost, or wall-clock latency, plus whole-run totals that breach configured caps.

We use a **robust** outlier test (median + MAD, not mean + stdev) so a single
huge step doesn't mask others, and so small samples don't produce nonsense.
Absolute floors prevent flagging trivially "slow" 5ms→50ms steps.
"""

from __future__ import annotations

from statistics import median

from ..schema import Trace
from .base import Detector, DetectorContext, FailureCategory, Finding


def _mad(values: list[float], med: float) -> float:
    if not values:
        return 0.0
    return median([abs(v - med) for v in values])


def _mean_ad(values: list[float], med: float) -> float:
    if not values:
        return 0.0
    return sum(abs(v - med) for v in values) / len(values)


class CostLatencyDetector(Detector):
    name = "cost_latency"
    category = FailureCategory.LATENCY_ANOMALY

    @classmethod
    def default_options(cls) -> dict:
        return {
            # robust z (modified) threshold for outliers
            "mad_z_threshold": 3.5,
            "min_samples": 4,
            # absolute floors below which we never flag latency/cost
            "latency_floor_ms": 1000.0,
            "cost_floor_usd": 0.05,
            # whole-run caps (None disables). Can be overridden via trace.metadata.
            "max_total_cost_usd": None,
            "max_total_tokens": None,
            "max_total_latency_ms": None,
        }

    def analyze(self, trace: Trace, ctx: DetectorContext) -> list[Finding]:
        findings: list[Finding] = []
        steps = trace.ordered()

        findings.extend(
            self._outliers(
                trace,
                values=[(s.index, s.duration_ms) for s in steps if s.duration_ms],
                floor=float(self.options["latency_floor_ms"]),
                unit="ms latency",
                category=FailureCategory.LATENCY_ANOMALY,
            )
        )
        findings.extend(
            self._outliers(
                trace,
                values=[(s.index, s.cost_usd) for s in steps if s.cost_usd],
                floor=float(self.options["cost_floor_usd"]),
                unit="USD",
                category=FailureCategory.COST_ANOMALY,
            )
        )

        findings.extend(self._caps(trace))
        return findings

    def _outliers(
        self, trace, values, floor, unit, category
    ) -> list[Finding]:
        if len(values) < int(self.options["min_samples"]):
            return []
        nums = [v for _, v in values]
        med = median(nums)
        mad = _mad(nums, med)
        # The modified z-score uses MAD, but MAD is 0 whenever a majority of
        # values are identical (common for latency/cost). In that case we fall
        # back to the mean absolute deviation so a lone outlier is still caught.
        use_mad = mad > 0
        mean_ad = _mean_ad(nums, med)
        if not use_mad and mean_ad == 0:
            return []  # all values identical → genuinely no outliers
        z_thr = float(self.options["mad_z_threshold"])
        out: list[Finding] = []
        for idx, v in values:
            if v < floor:
                continue
            if use_mad:
                z = 0.6745 * (v - med) / mad
            else:
                # 1.253314 scales mean-AD to a stdev-equivalent for normal data
                z = (v - med) / (1.253314 * mean_ad)
            if z >= z_thr:
                out.append(
                    self._finding(
                        trace,
                        category=category,
                        summary=f"Step {idx} is a {unit} outlier "
                        f"({v:.3g} vs median {med:.3g}).",
                        confidence=min(0.8, 0.4 + 0.05 * z),
                        evidence=[
                            f"Modified z-score {z:.1f} (threshold {z_thr})."
                        ],
                        step_indices=[idx],
                        remediation="Investigate this step for a slow/expensive "
                        "tool, oversized context, or a retry storm.",
                        metadata={"value": v, "median": med, "z": round(z, 2)},
                    )
                )
        return out

    def _caps(self, trace: Trace) -> list[Finding]:
        out: list[Finding] = []
        md = trace.metadata

        def cap(name: str, opt_key: str):
            v = md.get(name, self.options[opt_key])
            return float(v) if v is not None else None

        checks = [
            ("max_total_cost_usd", "max_total_cost_usd", trace.total_cost_usd, "USD", FailureCategory.COST_ANOMALY),
            ("max_total_tokens", "max_total_tokens", float(trace.total_tokens), "tokens", FailureCategory.COST_ANOMALY),
            ("max_total_latency_ms", "max_total_latency_ms", trace.duration_ms or 0.0, "ms", FailureCategory.LATENCY_ANOMALY),
        ]
        for md_key, opt_key, actual, unit, cat in checks:
            limit = cap(md_key, opt_key)
            if limit is not None and actual > limit:
                out.append(
                    self._finding(
                        trace,
                        category=cat,
                        summary=f"Run total {actual:.3g} {unit} exceeded cap "
                        f"{limit:.3g} {unit}.",
                        confidence=0.85,
                        evidence=[f"Total {unit}: {actual:.3g}; cap {limit:.3g}."],
                        remediation="Set and enforce per-run budgets; abort or "
                        "downshift the model when a cap is hit.",
                        metadata={"actual": actual, "limit": limit},
                    )
                )
        return out
