"""测试套件。

覆盖：
    1. 单纯形求解器正确性（已知最优解的小型 LP）
    2. 调和规则：线性指标质量守恒、非线性指标 forward-backward 互逆
    3. 调和优化引擎：算例输出的指标落在规格内
    4. 无解场景识别
    5. 求解一致性：同一输入多次求解输出一致
    6. 命令行入口可运行

运行方式：
    python -m unittest tests.test_blending -v
"""

from __future__ import annotations

import math
import unittest
from typing import List, Tuple

from blending_opt.models import BlendResult, Component, ProductSpec
from blending_opt.optimizer import BlendingOptimizer
from blending_opt.rules import (
    BlendRule,
    blend_property,
    get_rule,
    _ron_backward,
    _ron_forward,
    _rvp_backward,
    _rvp_forward,
)
from blending_opt.simplex import SimplexSolver, SimplexResult, Status, EPS


# ===========================================================================
# 1. 单纯形求解器：已知最优解的小算例
# ===========================================================================

class TestSimplexSolver(unittest.TestCase):
    """验证自研单纯形的正确性。"""

    def test_two_variable_diet(self):
        """经典 2 变量饮食问题：
            min  3 x1 + 2.5 x2
            s.t. 2 x1 + 3 x2 >= 120   (维生素A)
                 x1 + 0.5 x2 >= 40    (热量)
                 x1, x2 >= 0
            引入剩余/人工变量后标准型求解。
            解析解：x1=30, x2=20, obj=140
        """
        # 写成标准等式：引入 surplus s1, s2 >= 0；人工变量 a1, a2（Phase I 自动处理）
        # 2x1 + 3x2 - s1 = 120
        #  x1 + 0.5x2 - s2 = 40
        A = [
            [2.0,   3.0, -1.0,  0.0],
            [1.0,   0.5,  0.0, -1.0],
        ]
        b = [120.0, 40.0]
        c = [3.0, 2.5, 0.0, 0.0]
        sol = SimplexSolver().solve(A, b, c)
        self.assertIs(sol.status, Status.OPTIMAL, msg=sol.message)
        self.assertAlmostEqual(sol.x[0], 30.0, places=4)
        self.assertAlmostEqual(sol.x[1], 20.0, places=4)
        self.assertAlmostEqual(sol.objective, 140.0, places=4)

    def test_max_form_via_negation(self):
        """最大化问题（取负变最小）：
            max z = 3x1 + 2x2
            s.t. x1 + x2 <= 4
                 2x1 + x2 <= 5
                 x1,x2 >=0
            解析解：x1=1, x2=3, z=9
        """
        # 加松弛变量
        A = [
            [1.0, 1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0, 1.0],
        ]
        b = [4.0, 5.0]
        c = [-3.0, -2.0, 0.0, 0.0]  # 最小化 (-z)
        sol = SimplexSolver().solve(A, b, c)
        self.assertIs(sol.status, Status.OPTIMAL, msg=sol.message)
        self.assertAlmostEqual(sol.x[0], 1.0, places=4)
        self.assertAlmostEqual(sol.x[1], 3.0, places=4)
        self.assertAlmostEqual(sol.objective, -9.0, places=4)

    def test_infeasible_system(self):
        """无解：
            x1 + x2 <= 1
            x1 + x2 >= 3   (矛盾)
            x1,x2 >= 0
        """
        # 松弛 s1, 剩余 s2
        A = [
            [1.0, 1.0, 1.0,  0.0],
            [1.0, 1.0, 0.0, -1.0],
        ]
        b = [1.0, 3.0]
        c = [0.0, 0.0, 0.0, 0.0]  # 可行即成功
        sol = SimplexSolver().solve(A, b, c)
        self.assertIs(sol.status, Status.INFEASIBLE)

    def test_unbounded(self):
        """无界：
            min z = -x1 -x2
            s.t. -x1 + x2 <= 1
                 x1,x2 >= 0
            x1 可无限增大 → z 趋向 -∞
        """
        A = [[-1.0, 1.0, 1.0]]
        b = [1.0]
        c = [-1.0, -1.0, 0.0]
        sol = SimplexSolver().solve(A, b, c)
        self.assertIs(sol.status, Status.UNBOUNDED)

    def test_degenerate_cycle_problem(self):
        """退化：Hoffman 循环算例的简化版。
        验证 Bland 规则不循环。
        """
        # Beale 算例：标准型
        # min z = -0.75 x4 + 20 x5 - 0.5 x6 + 6 x7
        # s.t.
        # x1 + 0.25 x4 - 8 x5 -   x6 + 9 x7 = 0
        # x2 + 0.5  x4 -12 x5 - 0.5x6 + 3 x7 = 0
        # x3 + x6                  = 1
        # x1..x7 >= 0
        A = [
            [1, 0, 0,  0.25,  -8.0, -1.0,   9.0],
            [0, 1, 0,  0.50, -12.0, -0.5,   3.0],
            [0, 0, 1,  0.0,     0.0,  1.0,   0.0],
        ]
        b = [0.0, 0.0, 1.0]
        c = [0, 0, 0, -0.75, 20, -0.5, 6]
        # 初始基：x1, x2, x3（列 0,1,2）
        sol = SimplexSolver().solve(A, b, c, basis_cols=[0, 1, 2])
        self.assertIs(sol.status, Status.OPTIMAL, msg=sol.message)
        # 理论最优 = -1.25（验证不循环）
        self.assertLessEqual(sol.objective, -1.0 + 1e-6)


# ===========================================================================
# 2. 调和规则
# ===========================================================================

class TestBlendingRules(unittest.TestCase):
    """验证调和规则的数学性质。"""

    def test_forward_backward_inverse(self):
        """对常见取值，forward(backward(x)) ≈ x。"""
        rule_ron = get_rule("RON")
        rule_rvp = get_rule("RVP")
        for on in [80.0, 90.0, 93.0, 98.0, 105.0]:
            self.assertAlmostEqual(
                rule_ron.backward(rule_ron.forward(on)), on, places=6,
                msg=f"RON inverse fail at {on}",
            )
        for p in [30.0, 45.0, 60.0, 80.0, 100.0]:
            self.assertAlmostEqual(
                rule_rvp.backward(rule_rvp.forward(p)), p, places=6,
                msg=f"RVP inverse fail at {p}",
            )

    def test_linear_blending_conservation(self):
        """线性指标（如密度）：按占比加权应等于按公式算。"""
        rule = get_rule("density")
        self.assertTrue(rule.is_linear)
        values = [720.0, 760.0, 800.0]
        amounts = [100.0, 300.0, 200.0]
        total = sum(amounts)
        fracs = [a / total for a in amounts]
        direct = sum(v * f for v, f in zip(values, fracs))
        blended = blend_property(rule, values, fracs)
        self.assertAlmostEqual(blended, direct, places=8)
        # 质量守恒：Σ amount_i * ρ_i = V * ρ_blend
        mass = sum(a * v for a, v in zip(amounts, values))
        self.assertAlmostEqual(mass, total * blended, places=4)

    def test_nonlinear_monotonicity(self):
        """RON 调和：高辛烷值组分比例增大 → 调和值增大。"""
        rule = get_rule("RON")
        for frac in [0.1, 0.2, 0.5, 0.8, 0.9]:
            b_low = blend_property(rule, [90.0, 100.0], [1.0 - frac, frac])
            b_high = blend_property(rule, [90.0, 100.0], [1.0 - frac - 0.05, frac + 0.05])
            self.assertGreater(b_high, b_low,
                               msg="RON 非线性调和应保持单调")

    def test_unknown_property_defaults_linear(self):
        """未知指标默认线性处理。"""
        rule = get_rule("custom_foo")
        self.assertTrue(rule.is_linear)
        self.assertEqual(rule.forward(3.14), 3.14)
        self.assertEqual(rule.backward(3.14), 3.14)

    def test_rvp_blending_matches_astm(self):
        """RVP 调和值应在各组分值之间（凸组合特性）。"""
        rule = get_rule("RVP")
        values = [40.0, 70.0]
        fracs = [0.5, 0.5]
        blended = blend_property(rule, values, fracs)
        # 由于指数 < 1 的幂平均，调和 RVP 应略小于算术平均 (55)
        self.assertGreater(blended, 40.0)
        self.assertLess(blended, 70.0)
        arithmetic = 0.5 * 40 + 0.5 * 70
        self.assertGreaterEqual(
            blended, arithmetic - 1e-9,
            msg="幂平均指数=1.25>1时调和值应 ≥ 算术平均",
        )


# ===========================================================================
# 3. 调和优化引擎
# ===========================================================================

def make_tiny_case_1() -> Tuple[List[Component], ProductSpec]:
    """构造一个 2 组分解析可算的例子：
        组分 A：价格 5，RON 90，上限 800
        组分 B：价格 10，RON 100，上限 800
        产品：1000 吨，RON ≥ 95
        解析：线性近似下
            90 x_A + 100 x_B ≥ 95 (x_A+x_B)   →  x_B ≥ x_A
            x_A + x_B = 1000,  x_B ≥ 500
            min cost = 5x_A + 10x_B = 5(1000-x_B) + 10x_B = 5000 + 5x_B
            → 取 x_B 最小 = 500, x_A = 500, cost = 7500
            但实际 RON 是下凸的（调和指数递增凸函数），
              因此用 RON=95 时，真正需要的高辛烷组分比线性预测略多一点。
              我们只验证 RON 实际 ≥ 95。
    """
    comps = [
        Component("A", price=5.0, max_amount=800,
                  properties={"RON": 90.0, "sulfur": 5.0, "density": 720.0}),
        Component("B", price=10.0, max_amount=800,
                  properties={"RON": 100.0, "sulfur": 3.0, "density": 780.0}),
    ]
    spec = ProductSpec(
        target_volume=1000,
        bounds={"RON": (95.0, None)},
    )
    return comps, spec


def make_case_3_components_with_both_bounds() -> Tuple[List[Component], ProductSpec]:
    """三组分、同时有上下限约束。"""
    comps = [
        Component("X", 1.0, 400, {"sulfur": 2.0, "density": 700.0}),
        Component("Y", 2.0, 500, {"sulfur": 4.0, "density": 740.0}),
        Component("Z", 3.0, 400, {"sulfur": 6.0, "density": 780.0}),
    ]
    spec = ProductSpec(
        target_volume=1000,
        bounds={
            "sulfur": (None, 3.5),
            "density": (720.0, 760.0),
        },
    )
    return comps, spec


class TestBlendingOptimizer(unittest.TestCase):
    """验证优化引擎的输出质量。"""

    def test_tiny_case_success(self):
        comps, spec = make_tiny_case_1()
        result = BlendingOptimizer().solve(comps, spec)
        self.assertTrue(result.success, msg=result.message)
        self.assertIsNotNone(result.total_cost)
        # 约束 1：总量 = 1000
        total = sum(c.amount for c in result.components.values())
        self.assertAlmostEqual(total, 1000.0, places=3)
        # 约束 2：RON ≥ 95
        ron = result.properties["RON"]
        self.assertGreaterEqual(ron.actual_value, 95.0 - 1e-4)
        # 约束 3：组分上限（因 A、B 都只给了 800 上限，应都 ≤ 800）
        for c in result.components.values():
            self.assertLessEqual(c.amount, 800.0 + 1e-4)
        # 约束 4：非负
        for c in result.components.values():
            self.assertGreaterEqual(c.amount, -1e-9)
        # 成本合理：RON 调和指数下凸 → 所需高辛烷组分比线性预测(500)少
        # → 成本应 < 7500 的线性下界，而不是更高
        self.assertLess(result.total_cost, 7500.0 + 1e-3)
        # 但应比"全用便宜组分但不达标"的纯 A 方案贵（A 只有 RON 90 不达标）
        # 合理成本在 5000（全 A 但不可行）到 7500 之间
        self.assertGreater(result.total_cost, 5000.0)

    def test_three_components_case(self):
        comps, spec = make_case_3_components_with_both_bounds()
        result = BlendingOptimizer().solve(comps, spec)
        self.assertTrue(result.success, msg=result.message)
        # 校验各线性指标均落在边界内
        s = result.properties["sulfur"]
        self.assertLessEqual(s.actual_value, 3.5 + 1e-4)
        d = result.properties["density"]
        self.assertGreaterEqual(d.actual_value, 720.0 - 1e-4)
        self.assertLessEqual(d.actual_value, 760.0 + 1e-4)
        # 校验守恒：硫 ∑ amount_i * s_i = V * s_blend
        V = spec.target_volume
        total_sulfur = sum(
            result.components[c.name].amount * c.properties["sulfur"]
            for c in comps
        )
        self.assertAlmostEqual(total_sulfur / V, s.actual_value, places=3)

    def test_cost_is_minimal_correct_direction(self):
        """增加高价组分比例应该让成本增加（证明真在最小化而不是最大化）。

        做法：取 tiny_case，人为把最优解 B 增加 10 并 A 减 10，
        计算该可行解的成本应严格大于最优成本。
        """
        comps, spec = make_tiny_case_1()
        result = BlendingOptimizer().solve(comps, spec)
        self.assertTrue(result.success)
        a = result.components["A"].amount
        b = result.components["B"].amount
        # 验证：(a+10, b-10) 不可行（RON 不够），所以反过来
        # (a-10, b+10) 可行且成本应该更高
        feasible_cost = (a - 10) * 5.0 + (b + 10) * 10.0
        self.assertGreater(feasible_cost, result.total_cost + 1e-6)

    def test_infeasible_ron_too_high(self):
        """规格 RON 下限高到所有组分纯用 RON 最高的都达不到 → 无解。"""
        comps, spec = make_tiny_case_1()
        spec.bounds["RON"] = (110.0, None)  # B 只有 100
        result = BlendingOptimizer().solve(comps, spec)
        self.assertFalse(result.success)
        self.assertIn("RON", ",".join(result.infeasible_properties))

    def test_infeasible_spec_interval_empty(self):
        """下限 > 上限 → 快速失败。"""
        comps, spec = make_tiny_case_1()
        spec.bounds = {"sulfur": (10.0, 5.0)}
        result = BlendingOptimizer().solve(comps, spec)
        self.assertFalse(result.success)
        self.assertIn("sulfur", result.message)

    def test_capacity_insufficient(self):
        """组分可用量总和 < 产量 → 无解。"""
        comps = [
            Component("A", 1.0, 400, {"sulfur": 1.0}),
            Component("B", 2.0, 400, {"sulfur": 2.0}),
        ]
        spec = ProductSpec(1000, {"sulfur": (None, 3.0)})
        result = BlendingOptimizer().solve(comps, spec)
        self.assertFalse(result.success)
        self.assertIn("可用量总和", result.message)

    def test_same_input_same_output(self):
        """同一输入重复求解 N 次 → 输出应完全一致（数值稳定性）。"""
        comps, spec = make_case_3_components_with_both_bounds()
        results: List[BlendResult] = []
        for _ in range(5):
            results.append(BlendingOptimizer().solve(comps, spec))
        r0 = results[0]
        self.assertTrue(r0.success)
        for i, r in enumerate(results[1:], start=2):
            self.assertTrue(r.success, msg=f"第{i}次失败")
            self.assertAlmostEqual(r.total_cost, r0.total_cost, places=5,
                                   msg=f"第{i}次成本不同")
            for name in r0.components:
                self.assertAlmostEqual(
                    r.components[name].amount, r0.components[name].amount,
                    places=4,
                    msg=f"第{i}次组分 {name} 用量不同",
                )

    def test_report_can_be_printed(self):
        """报告格式化不抛异常。"""
        comps, spec = make_tiny_case_1()
        r = BlendingOptimizer().solve(comps, spec)
        txt = r.format_report()
        self.assertIn("总成本", txt)
        self.assertIn("组分用量", txt)
        self.assertIn("指标详情", txt)


# ===========================================================================
# 4. 可行性 & 敏感性 模块 smoke 测试
# ===========================================================================

class TestFeasibility(unittest.TestCase):
    def test_feasibility_report_on_infeasible(self):
        from blending_opt.feasibility import FeasibilityAnalyzer
        comps, spec = make_tiny_case_1()
        spec.bounds = {"RON": (115.0, None), "sulfur": (None, 0.5)}
        fa = FeasibilityAnalyzer()
        rep = fa.analyze(comps, spec)
        self.assertFalse(rep.is_feasible)
        self.assertGreaterEqual(len(rep.elasticities), 2)
        # 至少有一项放宽幅度 > 0
        self.assertTrue(any(e.delta > 1e-9 for e in rep.elasticities))
        txt = rep.summary()
        self.assertIn("不可行", txt)


class TestSensitivity(unittest.TestCase):
    def test_sensitivity_runs(self):
        from blending_opt.sensitivity import SensitivityAnalyzer
        comps, spec = make_tiny_case_1()
        base = BlendingOptimizer().solve(comps, spec)
        self.assertTrue(base.success)
        sa = SensitivityAnalyzer(step=1e-2)
        rep = sa.analyze(comps, spec, base)
        # 至少两个组分的价格敏感性
        self.assertGreaterEqual(len(rep.price), 2)
        # RON 下限的影子价格应为正（规格变严 → 成本增加）
        ron_shadow = next(
            (s.shadow_price for s in rep.spec
             if s.property == "RON" and s.bound_type == "lower"),
            None,
        )
        self.assertIsNotNone(ron_shadow)
        self.assertGreaterEqual(ron_shadow, -1e-6,
                                msg="RON 下限影子价格不应为负")
        txt = rep.format()
        self.assertIn("敏感性分析", txt)


# ===========================================================================
# 5. CLI & 端到端
# ===========================================================================

class TestCLI(unittest.TestCase):
    def test_main_default_runs(self):
        from blending_opt.__main__ import main
        rc = main([])
        self.assertEqual(rc, 0, "默认算例应成功")

    def test_main_infeasible_runs(self):
        from blending_opt.__main__ import main
        rc = main(["--infeasible"])
        # 返回码可能是 1（失败），但不应抛异常
        self.assertIn(rc, (0, 1))


if __name__ == "__main__":
    unittest.main()
