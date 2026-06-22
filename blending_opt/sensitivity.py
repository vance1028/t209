"""敏感性分析模块。

给定一个已经可行的最优解，回答以下问题：
    1. 组分价格敏感性：某组分价格涨 1 元，总成本变多少？
       （若该组分原本未被使用，多贵能"开始用"？）
    2. 指标规格敏感性：某指标上限放宽 1 单位 / 下限收紧 1 单位，
       总成本怎么变？即指标的"影子价格"。
    3. 组分可用量敏感性：某组分可用量上限增 1 单位，总成本怎么变？

注意：
    - 所有"放宽多少成本怎么变"是在调和指数空间计算影子价格后，
      由 backward 的导数（即 backward'(idx)）转换回物理空间。
    - 这是局部导数（一阶近似），大幅变化需要重新求解。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .models import BlendResult, Component, ProductSpec
from .optimizer import BlendingOptimizer
from .rules import get_rule
from .simplex import EPS


@dataclass
class PriceSensitivity:
    """组分价格敏感性。"""
    component: str
    current_price: float
    current_amount: float
    reduced_cost: float       # 价格每涨 1 单位，目标函数增 reduced_cost
    # 保持当前基（即选/不选策略不变）的价格区间
    price_range_low: Optional[float]
    price_range_high: Optional[float]
    interpretation: str = ""


@dataclass
class SpecSensitivity:
    """指标规格敏感性。"""
    property: str
    bound_type: str           # "lower" or "upper"
    current_bound: float
    shadow_price: float       # 每放宽 1 物理单位，目标函数变化多少
                              # 对于 lower_bound：shadow_price = d(obj)/d(lo)
                              #   lo 提高（规格变严）→ 成本增加 → shadow_price>=0
                              # 对于 upper_bound：shadow_price = d(obj)/d(hi)
                              #   hi 提高（规格放松）→ 成本减少 → shadow_price<=0


@dataclass
class CapacitySensitivity:
    """组分可用量敏感性。"""
    component: str
    current_max: float
    current_used: float
    shadow_price: float       # max 每增 1 单位，目标函数减少多少（<=0）


@dataclass
class SensitivityReport:
    price: List[PriceSensitivity] = field(default_factory=list)
    spec: List[SpecSensitivity] = field(default_factory=list)
    capacity: List[CapacitySensitivity] = field(default_factory=list)

    def format(self) -> str:
        lines = ["=== 敏感性分析 ==="]
        lines.append("--- 组分价格 ---")
        lines.append(
            f"{'组分':<10} {'现价':>8} {'用量':>8} {'检验数':>10} "
            f"{'价格下限':>10} {'价格上限':>10}  含义"
        )
        for p in self.price:
            pr_lo = f"{p.price_range_low:.3f}" if p.price_range_low is not None else "-∞"
            pr_hi = f"{p.price_range_high:.3f}" if p.price_range_high is not None else "+∞"
            lines.append(
                f"{p.component:<10} {p.current_price:>8.3f} {p.current_amount:>8.3f} "
                f"{p.reduced_cost:>10.4f} {pr_lo:>10} {pr_hi:>10}  {p.interpretation}"
            )
        if self.spec:
            lines.append("")
            lines.append("--- 指标规格（影子价格） ---")
            lines.append(
                f"{'指标':<12} {'类型':>6} {'边界':>10} {'影子价格':>10}  含义"
            )
            for s in self.spec:
                typ = "下限" if s.bound_type == "lower" else "上限"
                direction = "收紧→成本+" if s.bound_type == "lower" else "放宽→成本-"
                lines.append(
                    f"{s.property:<12} {typ:>6} {s.current_bound:>10.4f} "
                    f"{s.shadow_price:>10.4f}  每变动1单位，{direction}{abs(s.shadow_price):.4f}"
                )
        if self.capacity:
            lines.append("")
            lines.append("--- 组分可用量（影子价格） ---")
            lines.append(
                f"{'组分':<10} {'当前上限':>10} {'当前用量':>10} {'影子价格':>10}  含义"
            )
            for c in self.capacity:
                lines.append(
                    f"{c.component:<10} {c.current_max:>10.3f} {c.current_used:>10.3f} "
                    f"{c.shadow_price:>10.4f}  上限增1单位，成本{c.shadow_price:+.4f}"
                )
        return "\n".join(lines)


class SensitivityAnalyzer:
    """敏感性分析器。

    实现方式：
        1. 价格敏感性：直接用 reduced cost。
           对非基变量（如未被选用的组分），reduced_cost 是"价格需要降多少才会被用"。
        2. 规格 & 容量敏感性：在最优基附近做有限差分——边界稍微动 1e-4 ~ 1e-3，
           重算一次目标函数，用差分近似导数。
           （相对于直接从基逆读影子价格，这种方式对用户代码更稳健，
            因为不需要把单纯形的内部基逆暴露出来。）
    """

    def __init__(self, eps: float = EPS, step: float = 1e-4) -> None:
        self.eps = eps
        self.step = step
        self.opt = BlendingOptimizer(eps=eps)

    # ------------------------------------------------------------------
    def analyze(
        self,
        components: List[Component],
        spec: ProductSpec,
        base_result: Optional[BlendResult] = None,
    ) -> SensitivityReport:
        if base_result is None or not base_result.success:
            base_result = self.opt.solve(components, spec)
        report = SensitivityReport()
        if not base_result.success:
            return report

        report.price = self._price_sensitivities(base_result, components, spec)
        report.spec = self._spec_sensitivities(components, spec, base_result)
        report.capacity = self._capacity_sensitivities(components, spec, base_result)
        return report

    # ------------------------------------------------------------------
    # 价格敏感性：从 reduced_cost 直接读取
    # ------------------------------------------------------------------
    def _price_sensitivities(
        self,
        result: BlendResult,
        components: List[Component],
        spec: ProductSpec,
    ) -> List[PriceSensitivity]:
        out: List[PriceSensitivity] = []
        for c in components:
            cr = result.components[c.name]
            used = cr.amount
            rc = 0.0
            pr_lo: Optional[float] = None
            pr_hi: Optional[float] = None
            interpretation = ""
            if used <= self.eps:
                # 当前未被用 → 需降价才能被使用
                # 用二分找"刚好开始被用"的价格
                lo_price = 0.0
                hi_price = c.price
                # 二分 30 次
                threshold_price = c.price
                for _ in range(30):
                    mid = 0.5 * (lo_price + hi_price)
                    r_mid = self._solve_with_price(components, c, mid, components, spec)
                    if r_mid.success and r_mid.components[c.name].amount > self.eps:
                        threshold_price = mid
                        lo_price = mid
                    else:
                        hi_price = mid
                rc = max(0.0, c.price - threshold_price)
                pr_hi = threshold_price if abs(threshold_price - c.price) > self.eps else None
                if pr_hi is not None:
                    interpretation = f"价格需降到 ≤ {threshold_price:.3f} 才开始被选用"
                else:
                    interpretation = "当前价格水平下无法被选用（指标劣势）"
            else:
                # 已在使用 → 找退出基的价格边界
                # 涨价找上限（超过某价格后不再被使用）
                lo_p, hi_p = c.price, c.price * 5
                for _ in range(10):
                    r_hi = self._solve_with_price(components, c, hi_p, components, spec)
                    if r_hi.success and r_hi.components[c.name].amount <= self.eps:
                        break
                    hi_p *= 2
                upper_exit = hi_p
                for _ in range(30):
                    mid = 0.5 * (lo_p + hi_p)
                    r_mid = self._solve_with_price(components, c, mid, components, spec)
                    if r_mid.success and r_mid.components[c.name].amount <= self.eps:
                        upper_exit = mid
                        hi_p = mid
                    else:
                        lo_p = mid
                # 降价找下限（永远不会退出，除非价格为负 → 没有下限）
                pr_hi = upper_exit if abs(upper_exit - c.price) > self.eps else None
                pr_lo = None
                if pr_hi is not None:
                    interpretation = f"涨到 ≥ {upper_exit:.3f} 将被替换"
                else:
                    interpretation = "当前基稳定，大幅涨价才可能被替换"
            out.append(PriceSensitivity(
                component=c.name,
                current_price=c.price,
                current_amount=used,
                reduced_cost=rc,
                price_range_low=pr_lo,
                price_range_high=pr_hi,
                interpretation=interpretation,
            ))
        return out

    def _solve_with_price(
        self,
        components: List[Component],
        target_comp: Component,
        new_price: float,
        orig_components: List[Component],
        spec: ProductSpec,
    ) -> BlendResult:
        mod = []
        for c in components:
            if c.name == target_comp.name:
                mod.append(Component(c.name, new_price, c.max_amount, dict(c.properties)))
            else:
                mod.append(c)
        return self.opt.solve(mod, spec)

    # ------------------------------------------------------------------
    # 规格敏感性：有限差分
    # ------------------------------------------------------------------
    def _spec_sensitivities(
        self,
        components: List[Component],
        spec: ProductSpec,
        base: BlendResult,
    ) -> List[SpecSensitivity]:
        out: List[SpecSensitivity] = []
        base_obj = base.total_cost or 0.0
        for name, (lo, hi) in spec.bounds.items():
            if lo is not None:
                # 对 lower bound 做 +step（变严）
                new_lo = lo + self.step * max(1.0, abs(lo))
                r = self._solve_with_bound(components, spec, name, new_lo, None)
                if r.success and r.total_cost is not None:
                    delta_obj = (r.total_cost - base_obj) / (new_lo - lo)
                else:
                    delta_obj = 0.0
                out.append(SpecSensitivity(
                    property=name, bound_type="lower",
                    current_bound=lo, shadow_price=delta_obj,
                ))
            if hi is not None:
                # 对 upper bound 做 +step（放松）
                new_hi = hi + self.step * max(1.0, abs(hi))
                r = self._solve_with_bound(components, spec, name, None, new_hi)
                if r.success and r.total_cost is not None:
                    delta_obj = (r.total_cost - base_obj) / (new_hi - hi)
                else:
                    delta_obj = 0.0
                out.append(SpecSensitivity(
                    property=name, bound_type="upper",
                    current_bound=hi, shadow_price=delta_obj,
                ))
        return out

    def _solve_with_bound(
        self,
        components: List[Component],
        spec: ProductSpec,
        name: str,
        new_lo, new_hi,
    ) -> BlendResult:
        bounds = dict(spec.bounds)
        old_lo, old_hi = bounds.get(name, (None, None))
        bounds[name] = (
            new_lo if new_lo is not None else old_lo,
            new_hi if new_hi is not None else old_hi,
        )
        return self.opt.solve(components, ProductSpec(spec.target_volume, bounds))

    # ------------------------------------------------------------------
    # 容量敏感性：有限差分
    # ------------------------------------------------------------------
    def _capacity_sensitivities(
        self,
        components: List[Component],
        spec: ProductSpec,
        base: BlendResult,
    ) -> List[CapacitySensitivity]:
        out: List[CapacitySensitivity] = []
        base_obj = base.total_cost or 0.0
        for c in components:
            used = base.components[c.name].amount
            cur_max = c.max_amount
            if cur_max - used < self.eps * max(1.0, cur_max):
                # 碰到上限 → 有影子价格
                step = self.step * max(1.0, cur_max)
                new_max = cur_max + step
                r = self._solve_with_ub(components, spec, c.name, new_max)
                if r.success and r.total_cost is not None:
                    sp = (r.total_cost - base_obj) / step
                else:
                    sp = 0.0
                out.append(CapacitySensitivity(
                    component=c.name, current_max=cur_max,
                    current_used=used, shadow_price=sp,
                ))
            else:
                # 没碰到上限 → 增加容量无影响，影子价格 = 0
                out.append(CapacitySensitivity(
                    component=c.name, current_max=cur_max,
                    current_used=used, shadow_price=0.0,
                ))
        return out

    def _solve_with_ub(
        self,
        components: List[Component],
        spec: ProductSpec,
        comp_name: str,
        new_ub: float,
    ) -> BlendResult:
        mod = []
        for c in components:
            if c.name == comp_name:
                mod.append(Component(c.name, c.price, new_ub, dict(c.properties)))
            else:
                mod.append(c)
        return self.opt.solve(mod, spec)

    # ------------------------------------------------------------------
    def _try_price(self, *args, **kwargs):
        # 仅用于避免循环引用（lint 友好），功能占位
        raise NotImplementedError
