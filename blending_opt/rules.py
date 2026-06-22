"""调和规则模块。

定义各项质量指标的调和计算规则：
    - 线性指标（密度、硫含量等）：按体积/质量加权平均
    - 非线性指标（辛烷值、蒸气压等）：转换为调和指数后线性叠加，再反变换

关键约定：
    - 所有指标的混合，统一按"组分体积占比"做线性组合。
      如需按质量，调用方先做密度换算。
    - 非线性指标先经 forward() 映射到线性空间叠加，再经 backward() 还原。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class BlendRule:
    """单个指标的调和规则。

    Attributes:
        name:       指标名
        is_linear:  是否线性混合（True 时 forward/backward 为恒等）
        forward:    实际值 → 调和指数的变换
        backward:   调和指数 → 实际值的逆变换
        unit:       可选的单位标注，仅用于显示
    """
    name: str
    is_linear: bool
    forward: Callable[[float], float]
    backward: Callable[[float], float]
    unit: str = ""


# ---------------------------------------------------------------------------
# 1. 线性指标规则：恒等变换
# ---------------------------------------------------------------------------

def _identity(x: float) -> float:
    return x


def _make_linear(name: str, unit: str = "") -> BlendRule:
    return BlendRule(name=name, is_linear=True,
                     forward=_identity, backward=_identity, unit=unit)


# ---------------------------------------------------------------------------
# 2. 非线性指标：辛烷值（RON / MON）
#    采用工程上常用的经验调和指数形式：I = (ON - 70) ^ 2.2
#    参考文献：《石油产品调和计算》中的经验公式；该形式在常见 80~100 区间
#    下拟合良好，且 ON → I 严格单调递增，反变换存在。
# ---------------------------------------------------------------------------

_RON_OFFSET = 70.0
_RON_EXP = 2.2


def _ron_forward(on: float) -> float:
    if on <= _RON_OFFSET:
        # 极低辛烷值时保护，返回极小值以免反变换溢出
        return 0.0
    return (on - _RON_OFFSET) ** _RON_EXP


def _ron_backward(idx: float) -> float:
    if idx <= 0.0:
        return _RON_OFFSET
    return _RON_OFFSET + idx ** (1.0 / _RON_EXP)


# ---------------------------------------------------------------------------
# 3. 非线性指标：雷德蒸气压 (RVP)
#    采用 ASTM 推荐的调和指数法：I = P ^ 1.25
#    该方法等效于：Σ v_i * log(P_i) 的近似修正版，行业广泛采用。
# ---------------------------------------------------------------------------

_RVP_EXP = 1.25


def _rvp_forward(p: float) -> float:
    if p <= 0.0:
        return 0.0
    return p ** _RVP_EXP


def _rvp_backward(idx: float) -> float:
    if idx <= 0.0:
        return 0.0
    return idx ** (1.0 / _RVP_EXP)


# ---------------------------------------------------------------------------
# 内置规则注册表
# ---------------------------------------------------------------------------

BUILTIN_RULES: Dict[str, BlendRule] = {}


def _register(rule: BlendRule) -> None:
    BUILTIN_RULES[rule.name] = rule


# 线性指标（常见）
_register(_make_linear("density", "kg/m³"))
_register(_make_linear("sulfur", "mg/kg"))
_register(_make_linear("aromatics", "%"))
_register(_make_linear("olefins", "%"))
_register(_make_linear("benzene", "%"))
_register(_make_linear("oxygen", "%"))
_register(_make_linear("T10", "℃"))
_register(_make_linear("T50", "℃"))
_register(_make_linear("T90", "℃"))
_register(_make_linear("viscosity", "mm²/s"))

# 非线性指标
_register(BlendRule(name="RON", is_linear=False,
                    forward=_ron_forward, backward=_ron_backward, unit=""))
_register(BlendRule(name="MON", is_linear=False,
                    forward=_ron_forward, backward=_ron_backward, unit=""))
_register(BlendRule(name="RVP", is_linear=False,
                    forward=_rvp_forward, backward=_rvp_backward, unit="kPa"))


LINEAR_INDICES: Tuple[str, ...] = tuple(
    n for n, r in BUILTIN_RULES.items() if r.is_linear
)
NONLINEAR_INDICES: Tuple[str, ...] = tuple(
    n for n, r in BUILTIN_RULES.items() if not r.is_linear
)
ALL_INDICES: Tuple[str, ...] = tuple(BUILTIN_RULES.keys())


def get_rule(name: str) -> BlendRule:
    """获取指标规则。未知指标默认按线性处理（用户自定义属性时的安全回退）。"""
    if name in BUILTIN_RULES:
        return BUILTIN_RULES[name]
    return _make_linear(name)


def blend_property(
    rule: BlendRule,
    values: List[float],
    fractions: List[float],
) -> float:
    """按规则计算调和后的指标值。

    Args:
        rule:      指标规则
        values:    各组分该指标的实际值列表 [v1, v2, ..., vn]
        fractions: 各组分的体积/质量占比列表，和应为 1

    Returns:
        调和后的实际指标值
    """
    if len(values) != len(fractions):
        raise ValueError("values 与 fractions 长度不一致")
    # 调和指数空间内线性加权
    blended_index = sum(
        rule.forward(v) * f for v, f in zip(values, fractions)
    )
    return rule.backward(blended_index)


def blend_gradient(
    rule: BlendRule,
    values: List[float],
    fractions: List[float],
) -> List[float]:
    """计算"调和后实际值"对各组分用量（绝对量，非占比）的梯度系数。

    用于将指标约束线性化，组装到 LP 约束矩阵中。

    数学推导：
        令 V = Σ x_i（总量），f_i = x_i / V
        调和指数 I_blend = Σ f_i * F(v_i)  （F 为 forward）
        实际值 P = B(I_blend)  （B 为 backward）
        ∂P/∂x_i = B'(I) · [F(v_i) - I_blend] / V

    注意：在目标产量固定的 LP 中，V 是常数，因此该梯度是常向量，
          指标约束 P ∈ [L, U] 可被写为：
              Σ (∂P/∂x_i) · (x_i - x_i^0) + P^0 ∈ [L, U]
          但在本引擎中我们采用更直接的做法：
          在调和指数空间内直接写约束（见 optimizer 模块），
          这里仅提供梯度用于敏感性分析等后处理场景。
    """
    total = sum(fractions)
    if total <= 0:
        return [0.0] * len(values)
    indices = [rule.forward(v) for v in values]
    i_blend = sum(i * f for i, f in zip(indices, fractions)) / total
    # backward'(x) 用数值差分避免手动求导失误；步长取相对值
    eps = max(1e-10, abs(i_blend) * 1e-8)
    deriv = (rule.backward(i_blend + eps) - rule.backward(i_blend - eps)) / (2 * eps)
    return [deriv * (indices[i] - i_blend) / total for i in range(len(values))]
