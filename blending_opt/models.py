"""数据模型定义。

定义组分、产品规格、求解结果等核心数据结构。
使用 dataclass 以获得清晰的字段声明和友好的 repr。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Component:
    """调和组分（半成品油料）。

    Attributes:
        name:       组分名称，用于输出展示和约束冲突定位
        price:      单价（元/吨 或 元/立方米，需全局保持一致）
        max_amount: 最大可用量（与产量单位相同）
        properties: 各项质量属性的取值字典，键为指标名
    """
    name: str
    price: float
    max_amount: float
    properties: Dict[str, float]


@dataclass
class ProductSpec:
    """目标产品规格。

    Attributes:
        target_volume: 目标产量（与组分可用量单位相同）
        bounds:        各项指标的 (下限, 上限) 区间，None 表示无约束
    """
    target_volume: float
    bounds: Dict[str, Tuple[Optional[float], Optional[float]]]


@dataclass
class VariableMap:
    """LP 变量与物理量的映射关系，供结果解码与敏感性分析使用。"""

    component_vars: Dict[str, int]       # 组分名 → LP 列索引
    slack_lower: Dict[str, int]          # 指标名 → 下限松弛变量列索引
    slack_upper: Dict[str, int]          # 指标名 → 上限松弛变量列索引
    slack_ub: Dict[str, int]             # 组分名 → 用量上限松弛变量列索引
    total_eq_slack: int                  # 总量等式的人工变量列索引（phase1）
    property_order: List[str]            # 指标排列顺序


@dataclass
class PropertyResult:
    """单个指标的调和结果。"""
    name: str
    actual_value: float
    lower_bound: Optional[float]
    upper_bound: Optional[float]
    margin_lower: float     # actual - lower，越大越安全
    margin_upper: float     # upper - actual，越大越安全
    is_binding_lower: bool  # 是否贴着下限
    is_binding_upper: bool  # 是否贴着上限


@dataclass
class ComponentResult:
    """单组分的调和结果。"""
    name: str
    amount: float
    fraction: float         # 占总量比例 (0~1)
    cost: float             # 成本贡献 = price * amount
    hits_upper_bound: bool  # 是否触到可用量上限
    price: float


@dataclass
class BlendResult:
    """完整的调和求解结果。"""

    success: bool
    message: str
    total_cost: Optional[float] = None
    components: Dict[str, ComponentResult] = field(default_factory=dict)
    properties: Dict[str, PropertyResult] = field(default_factory=dict)
    infeasible_properties: List[str] = field(default_factory=list)
    binding_constraints: List[str] = field(default_factory=list)
    iterations: int = 0

    def format_report(self) -> str:
        """格式化输出报告（不依赖 GUI）。"""
        lines = []
        if not self.success:
            lines.append(f"[失败] {self.message}")
            if self.infeasible_properties:
                lines.append(f"  冲突指标: {', '.join(self.infeasible_properties)}")
            return "\n".join(lines)

        lines.append(f"[成功] 总成本: {self.total_cost:.4f} (迭代 {self.iterations} 步)")
        lines.append("")
        lines.append("=== 组分用量 ===")
        lines.append(f"{'组分':<12} {'用量':>10} {'占比':>8} {'成本':>12} {'触顶':>6}")
        for r in self.components.values():
            lines.append(
                f"{r.name:<12} {r.amount:>10.4f} {r.fraction:>7.3%} {r.cost:>12.4f} "
                f"{'是' if r.hits_upper_bound else '否':>6}"
            )
        lines.append("")
        lines.append("=== 指标详情 ===")
        lines.append(f"{'指标':<12} {'实际值':>10} {'下限':>8} {'上限':>8} {'下限余量':>10} {'上限余量':>10}")
        for p in self.properties.values():
            lb = f"{p.lower_bound:.4f}" if p.lower_bound is not None else "-"
            ub = f"{p.upper_bound:.4f}" if p.upper_bound is not None else "-"
            lines.append(
                f"{p.name:<12} {p.actual_value:>10.4f} {lb:>8} {ub:>8} "
                f"{p.margin_lower:>10.4f} {p.margin_upper:>10.4f}"
            )
        if self.binding_constraints:
            lines.append("")
            lines.append(f"紧约束: {', '.join(self.binding_constraints)}")
        return "\n".join(lines)
