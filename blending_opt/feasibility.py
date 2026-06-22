"""可行性诊断模块。

当规格过于苛刻导致无可行解时，提供：
    1. 冲突约束定位（IIS：极小不可行子系统近似识别）
    2. "需要放宽多少才有解"的量化估计（逐个约束做弹性扫描）

实现思路：
    - 对于每个上下界约束，尝试单边放松一个幅度 delta，然后重新求解；
      记录使问题变为可行所需的最小放宽幅度。
    - 这是工程上的实用做法，计算量为 O(K) 次求解（K 为约束数，通常很小）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .models import BlendResult, Component, ProductSpec
from .optimizer import BlendingOptimizer
from .rules import get_rule
from .simplex import EPS


@dataclass
class ConstraintElasticity:
    """单个约束的弹性（放宽到可行所需的幅度）。"""
    name: str
    kind: str                    # "lower" / "upper" / "max_amount" / "total"
    current_value: Optional[float]
    feasible_value: float        # 放宽后的值（可能与当前相同，若已可行）
    delta: float                 # 放宽量（>=0，越小说明越不关键）
    criticality: float           # 归一化严重程度（0~1，越大越关键）


@dataclass
class FeasibilityReport:
    is_feasible: bool
    original_result: BlendResult
    elasticities: List[ConstraintElasticity] = field(default_factory=list)

    def summary(self) -> str:
        if self.is_feasible:
            return "原问题可行。"
        if not self.elasticities:
            return "无法分析（可能是输入数据完全无效）。"
        lines = ["原问题不可行。各约束放宽建议（按严重程度）："]
        sorted_elas = sorted(self.elasticities, key=lambda e: -e.criticality)
        for e in sorted_elas:
            if e.delta <= 1e-12:
                tag = "（非关键）"
            else:
                tag = ""
            lines.append(
                f"  - {e.name}[{e.kind}]: 当前={e.current_value} "
                f"→ 可行值={e.feasible_value:.4g}  放宽={e.delta:.4g} {tag}"
            )
        return "\n".join(lines)


class FeasibilityAnalyzer:
    """可行性分析器。"""

    def __init__(self, eps: float = EPS) -> None:
        self.eps = eps
        self.opt = BlendingOptimizer(eps=eps)

    def analyze(
        self,
        components: List[Component],
        spec: ProductSpec,
    ) -> FeasibilityReport:
        """执行可行性分析。"""
        original = self.opt.solve(components, spec)
        if original.success:
            return FeasibilityReport(
                is_feasible=True, original_result=original
            )

        elas: List[ConstraintElasticity] = []

        # --- 指标约束的弹性扫描 ---
        max_delta_any = 0.0
        for name, (lo, hi) in spec.bounds.items():
            rule = get_rule(name)
            # 取下界和上界：扫描放宽幅度
            # （下界放松 = 数值减小，上界放松 = 数值增大）
            if lo is not None:
                feasible_lo, delta = self._scan_lower(
                    components, spec, name, lo
                )
                elas.append(
                    ConstraintElasticity(
                        name=name, kind="lower",
                        current_value=lo, feasible_value=feasible_lo,
                        delta=delta, criticality=0.0,  # 稍后归一化
                    )
                )
                max_delta_any = max(max_delta_any, delta)
            if hi is not None:
                feasible_hi, delta = self._scan_upper(
                    components, spec, name, hi
                )
                elas.append(
                    ConstraintElasticity(
                        name=name, kind="upper",
                        current_value=hi, feasible_value=feasible_hi,
                        delta=delta, criticality=0.0,
                    )
                )
                max_delta_any = max(max_delta_any, delta)

        # --- 组分可用量上限：扫描增加幅度 ---
        for comp in components:
            feasible_ub, delta = self._scan_ub(components, spec, comp)
            elas.append(
                ConstraintElasticity(
                    name=comp.name, kind="max_amount",
                    current_value=comp.max_amount, feasible_value=feasible_ub,
                    delta=delta, criticality=0.0,
                )
            )
            max_delta_any = max(max_delta_any, delta)

        # --- 归一化 criticality ---
        if max_delta_any > 0:
            for e in elas:
                e.criticality = min(1.0, e.delta / max_delta_any)
        return FeasibilityReport(
            is_feasible=False, original_result=original, elasticities=elas,
        )

    # ------------------------------------------------------------------
    # 二分扫描：对单个约束做参数松弛
    # ------------------------------------------------------------------
    def _scan_lower(
        self,
        components: List[Component],
        spec: ProductSpec,
        name: str,
        orig_lo: float,
    ) -> Tuple[float, float]:
        """找到使问题可行的最小下界降低（即返回最小可行的 lo'，≤ orig_lo）。"""
        # 上界候选：所有组分该指标的最小值
        vals = [c.properties[name] for c in components
                if name in c.properties]
        if not vals:
            return orig_lo, 0.0
        vmin = min(vals)
        if vmin >= orig_lo - self.eps:
            # 理论上完全可以，可能是和其它约束冲突 → 无法通过此约束单独放松解决
            return orig_lo, 0.0

        # 二分在 [vmin, orig_lo] 之间找最大（即约束最紧）且可行的值
        lo_bound = vmin
        hi_bound = orig_lo
        best = lo_bound
        for _ in range(30):  # 30 次二分 ≈ 1e-9 精度
            mid = 0.5 * (lo_bound + hi_bound)
            if self._try_with_bound(components, spec, name, mid, None):
                best = mid
                lo_bound = mid
            else:
                hi_bound = mid
        delta = orig_lo - best
        return best, max(0.0, delta)

    def _scan_upper(
        self,
        components: List[Component],
        spec: ProductSpec,
        name: str,
        orig_hi: float,
    ) -> Tuple[float, float]:
        """找到使问题可行的最小上界升高（即返回最小可行的 hi'，≥ orig_hi）。"""
        vals = [c.properties[name] for c in components
                if name in c.properties]
        if not vals:
            return orig_hi, 0.0
        vmax = max(vals)
        if vmax <= orig_hi + self.eps:
            return orig_hi, 0.0

        lo_bound = orig_hi
        hi_bound = vmax
        best = hi_bound
        for _ in range(30):
            mid = 0.5 * (lo_bound + hi_bound)
            if self._try_with_bound(components, spec, name, None, mid):
                best = mid
                hi_bound = mid
            else:
                lo_bound = mid
        delta = best - orig_hi
        return best, max(0.0, delta)

    def _scan_ub(
        self,
        components: List[Component],
        spec: ProductSpec,
        comp: Component,
    ) -> Tuple[float, float]:
        """检查增加该组分的可用量是否能让问题可行；返回最小需要的 max_amount。"""
        if comp.max_amount >= spec.target_volume - self.eps:
            return comp.max_amount, 0.0

        lo_bound = comp.max_amount
        hi_bound = max(spec.target_volume, comp.max_amount * 2)
        # 逐步扩大 hi_bound 直到可行
        for _ in range(10):
            if self._try_with_ub(components, spec, comp, hi_bound):
                break
            hi_bound *= 2
        else:
            # 即使非常多也不可行 → 不是这个约束的问题
            return comp.max_amount, 0.0

        best = hi_bound
        for _ in range(30):
            mid = 0.5 * (lo_bound + hi_bound)
            if self._try_with_ub(components, spec, comp, mid):
                best = mid
                hi_bound = mid
            else:
                lo_bound = mid
        delta = best - comp.max_amount
        return best, max(0.0, delta)

    # ------------------------------------------------------------------
    # 尝试求解（构造临时 spec / components）
    # ------------------------------------------------------------------
    def _try_with_bound(
        self,
        components: List[Component],
        spec: ProductSpec,
        name: str,
        new_lo: Optional[float],
        new_hi: Optional[float],
    ) -> bool:
        new_bounds = dict(spec.bounds)
        old_lo, old_hi = new_bounds.get(name, (None, None))
        new_bounds[name] = (
            new_lo if new_lo is not None else old_lo,
            new_hi if new_hi is not None else old_hi,
        )
        tmp_spec = ProductSpec(target_volume=spec.target_volume, bounds=new_bounds)
        return self.opt.solve(components, tmp_spec).success

    def _try_with_ub(
        self,
        components: List[Component],
        spec: ProductSpec,
        comp: Component,
        new_ub: float,
    ) -> bool:
        new_comps = []
        for c in components:
            if c.name == comp.name:
                new_comps.append(Component(
                    name=c.name, price=c.price, max_amount=new_ub,
                    properties=dict(c.properties),
                ))
            else:
                new_comps.append(c)
        return self.opt.solve(new_comps, spec).success
