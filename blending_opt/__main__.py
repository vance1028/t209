"""命令行入口：内置一个典型的汽油调和算例。

运行方式：
    python -m blending_opt              # 默认算例（92#汽油）
    python -m blending_opt --infeasible # 无解算例演示
    python -m blending_opt --sensitivity # 算例+敏感性分析
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Tuple

from .models import Component, ProductSpec
from .optimizer import BlendingOptimizer
from .feasibility import FeasibilityAnalyzer
from .sensitivity import SensitivityAnalyzer


def build_gasoline_93_example() -> Tuple[List[Component], ProductSpec]:
    """典型的 92# 汽油调和算例（参数为工程示例数据，非真实炼厂）。

    组分：
        - 催化裂化汽油 (FCC)：便宜、辛烷值中、硫较高
        - 重整汽油 (REFORM)：贵、高辛烷值、低硫
        - 烷基化油 (ALK)：贵、高辛烷值、极干净
        - MTBE：含氧添加剂，高辛烷值，较贵
        - 直馏汽油 (SR)：便宜、低辛烷值、低硫
    """
    components = [
        Component(
            name="FCC", price=6800, max_amount=500,
            properties={
                "RON": 93.0, "MON": 81.0, "RVP": 62.0,
                "sulfur": 50.0, "aromatics": 35.0, "olefins": 45.0,
                "benzene": 1.5, "density": 740.0,
            },
        ),
        Component(
            name="REFORM", price=7800, max_amount=400,
            properties={
                "RON": 102.0, "MON": 89.0, "RVP": 45.0,
                "sulfur": 5.0, "aromatics": 65.0, "olefins": 2.0,
                "benzene": 4.5, "density": 795.0,
            },
        ),
        Component(
            name="ALK", price=8200, max_amount=250,
            properties={
                "RON": 96.0, "MON": 94.0, "RVP": 50.0,
                "sulfur": 1.0, "aromatics": 1.0, "olefins": 0.5,
                "benzene": 0.05, "density": 695.0,
            },
        ),
        Component(
            name="MTBE", price=8000, max_amount=200,
            properties={
                "RON": 118.0, "MON": 102.0, "RVP": 55.0,
                "sulfur": 0.0, "aromatics": 0.0, "olefins": 0.0,
                "benzene": 0.0, "density": 740.0, "oxygen": 18.0,
            },
        ),
        Component(
            name="SR", price=6200, max_amount=400,
            properties={
                "RON": 68.0, "MON": 64.0, "RVP": 68.0,
                "sulfur": 20.0, "aromatics": 10.0, "olefins": 2.0,
                "benzene": 0.8, "density": 725.0,
            },
        ),
    ]
    # 国 V 92# 汽油关键指标（示例，非真实完整国标）
    # 硫 10mg/kg 是严标准，因此调和时必须控制高硫 FCC/SR 的比例
    spec = ProductSpec(
        target_volume=1000,
        bounds={
            "RON": (92.0, None),          # ≥ 92
            "MON": (80.0, None),          # ≥ 80
            "RVP": (None, 65.0),          # ≤ 65 kPa（夏用）
            "sulfur": (None, 10.0),       # ≤ 10 mg/kg (国 V)
            "aromatics": (None, 40.0),    # ≤ 40% v/v
            "olefins": (None, 28.0),      # ≤ 28% v/v
            "benzene": (None, 1.2),       # ≤ 1.2% v/v
            "density": (720.0, 780.0),    # 密度区间放宽至合理
        },
    )
    return components, spec


def build_infeasible_example() -> Tuple[List[Component], ProductSpec]:
    """构造一个无解的算例：规格太严、无任何组合能满足。"""
    components, spec = build_gasoline_93_example()
    # 把 RON 下限提至 110：即使全用 MTBE 也只有 118，MON 太低
    spec.bounds["RON"] = (110.0, None)
    spec.bounds["sulfur"] = (None, 1.0)   # 硫 ≤1，FCC 有 150，能用的只剩下 ALK+MTBE，量不够
    return components, spec


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="blending_opt",
        description="油品调和优化引擎（自研单纯形法）",
    )
    parser.add_argument("--infeasible", action="store_true",
                        help="运行无解算例，并给出放宽建议")
    parser.add_argument("--sensitivity", action="store_true",
                        help="在求解后附加敏感性分析报告")
    parser.add_argument("--target", type=float, default=None,
                        help="覆盖目标产量（吨）")
    parser.add_argument("--volume", type=float, default=1000,
                        help="目标产量，默认 1000")
    args = parser.parse_args(argv)

    print("=" * 72)
    print("  油品调和优化计算引擎  (线性规划 / 自研两阶段单纯形法)")
    print("=" * 72)

    if args.infeasible:
        print()
        print(">>> 运行【无解算例】：RON≥110 且 硫≤1，规格极严")
        print()
        comps, spec = build_infeasible_example()
        result = BlendingOptimizer().solve(comps, spec)
        print(result.format_report())
        print()
        print(">>> 可行性诊断：找出最需要放宽的约束")
        report = FeasibilityAnalyzer().analyze(comps, spec)
        print(report.summary())
        return 0

    comps, spec = build_gasoline_93_example()
    if args.target is not None:
        spec.target_volume = args.target
    else:
        spec.target_volume = args.volume

    print()
    print(f">>> 输入：{len(comps)} 种组分，目标产量 {spec.target_volume} 吨")
    for c in comps:
        print(f"    {c.name:<8} 价格={c.price:<6} 上限={c.max_amount:<5.0f}  "
              f"RON={c.properties['RON']}  硫={c.properties['sulfur']}")
    print(f">>> 产品规格：")
    for k, (lo, hi) in spec.bounds.items():
        lo_str = f"{lo}" if lo is not None else "-∞"
        hi_str = f"{hi}" if hi is not None else "+∞"
        print(f"    {k:<12}  ∈  [{lo_str}, {hi_str}]")

    opt = BlendingOptimizer()
    result = opt.solve(comps, spec)

    print()
    print(result.format_report())

    if args.sensitivity and result.success:
        print()
        print(">>> 运行敏感性分析（可能需几秒）...")
        sens = SensitivityAnalyzer(step=1e-3).analyze(comps, spec, result)
        print(sens.format())

    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
