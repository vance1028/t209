"""优化引擎：把调和问题组装为标准 LP 并调用单纯形求解。

核心技巧（关键正确性保证）：
    设指标 p 的调和：
        p_blend = B( Σ (x_i / V) · F(p_i) )
    其中 F 为 forward（实际→调和指数），B 为 backward（调和指数→实际），均单调递增。
    要求 L ≤ p_blend ≤ U，等价于：
        F(L) ≤ Σ (x_i / V) · F(p_i) ≤ F(U)
    两边乘 V（正数，不等号方向不变）：
        V·F(L) ≤ Σ x_i · F(p_i) ≤ V·F(U)
    这是 **关于 x_i 的线性约束**。全部约束都是线性的 → 问题是 LP。

本模块职责：
    1. 收集涉及的指标、取二者并集（组分属性 ∩ 产品规格）
    2. 对每个约束在调和指数空间写出上下界
    3. 引入松弛/剩余变量，把不等式写成标准型等式
    4. 调用 SimplexSolver
    5. 解码：把 LP 解翻译回物理量，计算实际调和值与余量
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .models import (
    BlendResult,
    Component,
    ComponentResult,
    ProductSpec,
    PropertyResult,
    VariableMap,
)
from .rules import BlendRule, get_rule
from .simplex import EPS, SimplexResult, SimplexSolver, Status


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------

class BlendingOptimizer:
    """油品调和优化器。"""

    def __init__(self, max_iter: int = 50000, eps: float = EPS) -> None:
        self.solver = SimplexSolver(max_iter=max_iter, eps=eps)
        self.eps = eps
        self._last_lp: Optional[dict] = None  # 调试用：最近一次 LP

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def solve(
        self,
        components: List[Component],
        spec: ProductSpec,
    ) -> BlendResult:
        """求解最优调和配方。"""

        # --- 前置校验：基本可行性 ---
        pre_check = self._pre_check(components, spec)
        if pre_check is not None:
            return pre_check

        # --- 收集涉及的指标 ---
        prop_names = self._collect_properties(components, spec)

        # --- 构建标准形式 LP ---
        A, b, c, var_map, meta = self._build_lp(components, spec, prop_names)
        self._last_lp = {"A": A, "b": b, "c": c, "var_map": var_map, "meta": meta}

        # --- 调用单纯形 ---
        sol: SimplexResult = self.solver.solve(A, b, c)

        # --- 解码结果 ---
        return self._decode(sol, components, spec, prop_names, var_map, meta)

    # ------------------------------------------------------------------
    # 阶段 0：前置快速校验（能提前失败就不跑大矩阵）
    # ------------------------------------------------------------------
    def _pre_check(
        self,
        components: List[Component],
        spec: ProductSpec,
    ) -> Optional[BlendResult]:
        if spec.target_volume <= self.eps:
            return BlendResult(
                success=False, message=f"目标产量必须为正（当前={spec.target_volume}）",
            )
        if not components:
            return BlendResult(success=False, message="未提供任何组分")
        total_max = sum(c.max_amount for c in components)
        if total_max < spec.target_volume - self.eps:
            return BlendResult(
                success=False,
                message=(
                    f"组分可用量总和 ({total_max:.4f}) "
                    f"< 目标产量 ({spec.target_volume:.4f})"
                ),
            )
        # 规格区间本身为空：lower > upper
        empty = []
        for name, (lo, hi) in spec.bounds.items():
            if lo is not None and hi is not None and lo > hi + self.eps:
                empty.append(name)
        if empty:
            return BlendResult(
                success=False,
                message=f"规格区间为空（下限>上限）: {', '.join(empty)}",
                infeasible_properties=empty,
            )
        # 组分指标取值范围与产品规格完全脱节：单项可快速判无解
        infeasible = []
        for name, (lo, hi) in spec.bounds.items():
            vals = [c.properties.get(name) for c in components
                    if c.properties.get(name) is not None]
            if not vals:
                continue
            vmin = min(vals); vmax = max(vals)
            # 调和后只能落在 [vmin, vmax] 之间（调和函数单调，凸组合）
            if lo is not None and vmax < lo - self.eps:
                infeasible.append(f"{name}(最高{vmax:.4f}<下限{lo:.4f})")
            if hi is not None and vmin > hi + self.eps:
                infeasible.append(f"{name}(最低{vmin:.4f}>上限{hi:.4f})")
        if infeasible:
            return BlendResult(
                success=False,
                message=f"组分属性范围与规格脱节，无可行解: {'; '.join(infeasible)}",
                infeasible_properties=infeasible,
            )
        return None

    # ------------------------------------------------------------------
    # 阶段 1：确定要处理哪些指标
    # ------------------------------------------------------------------
    def _collect_properties(
        self,
        components: List[Component],
        spec: ProductSpec,
    ) -> List[str]:
        names = set()
        for c in components:
            names.update(c.properties.keys())
        names.update(spec.bounds.keys())
        return sorted(names)

    # ------------------------------------------------------------------
    # 阶段 2：组装标准形式 LP
    # ------------------------------------------------------------------
    def _build_lp(
        self,
        components: List[Component],
        spec: ProductSpec,
        prop_names: List[str],
    ) -> Tuple[List[List[float]], List[float], List[float], VariableMap, dict]:
        n = len(components)  # 原变量数 = 组分数
        V = spec.target_volume

        # 逐指标确定哪些有下界、哪些有上界
        # 每个下界约束 → 1 行 + 1 个剩余变量（surplus, ≥0）
        # 每个上界约束 → 1 行 + 1 个松弛变量（slack,  ≥0）
        # 每个组分用量上限 → 1 行 + 1 个上限松弛
        # 总量固定 → 1 行等式
        row_idx = 0
        rows: List[List[float]] = []
        rhs: List[float] = []
        slack_lower: Dict[str, int] = {}
        slack_upper: Dict[str, int] = {}
        slack_ub: Dict[str, int] = {}

        # ---- (1) 总量等式行 ----
        rows.append([1.0] * n)  # 后面追加松弛变量列
        rhs.append(V)
        row_total = 0
        row_idx += 1

        # ---- (2) 指标约束 ----
        prop_rows: Dict[str, Tuple[int, int]] = {}  # name → (lo_row, hi_row)
        for name in prop_names:
            rule = get_rule(name)
            lo, hi = spec.bounds.get(name, (None, None))
            # 先在调和指数空间计算各组分的"系数"
            coefs = []
            for c in components:
                raw = c.properties.get(name)
                if raw is None:
                    coefs.append(0.0)
                else:
                    coefs.append(rule.forward(raw))
            lo_row = -1
            hi_row = -1
            if lo is not None:
                # Σ x_i · F(p_i) - s = V · F(lo)    s≥0
                target = V * rule.forward(lo)
                rows.append(list(coefs))  # 后补 s 列
                rhs.append(target)
                lo_row = row_idx
                row_idx += 1
            if hi is not None:
                # Σ x_i · F(p_i) + t = V · F(hi)    t≥0
                target = V * rule.forward(hi)
                rows.append(list(coefs))
                rhs.append(target)
                hi_row = row_idx
                row_idx += 1
            prop_rows[name] = (lo_row, hi_row)

        # ---- (3) 组分用量上限约束 ----
        ub_rows: Dict[str, int] = {}  # 组件名 → 行号
        for i, c in enumerate(components):
            if c.max_amount >= V - self.eps:
                # 此组分单拿出来就能满足全量 → 不单独生成约束
                # （由总量等式 + 其他变量非负隐含 x_i ≤ V ≤ max_amount）
                continue
            # x_i + u_i = max_amount,  u_i≥0
            row = [0.0] * n
            row[i] = 1.0
            rows.append(row)
            rhs.append(c.max_amount)
            ub_rows[c.name] = row_idx
            row_idx += 1

        # ---- (4) 扩展列：追加剩余/松弛变量 ----
        m = row_idx  # 总行数
        col_cursor = n  # 下一个可用列索引

        # 总量等式是无松弛等式 → Phase I 自动补人工变量

        for name in prop_names:
            lo_row, hi_row = prop_rows[name]
            if lo_row >= 0:
                # 对下界约束追加 surplus 列 (-1)
                col = col_cursor
                slack_lower[name] = col
                for r in range(m):
                    rows[r].append(-1.0 if r == lo_row else 0.0)
                col_cursor += 1
            if hi_row >= 0:
                # 对上界约束追加 slack 列 (+1)
                col = col_cursor
                slack_upper[name] = col
                for r in range(m):
                    rows[r].append(1.0 if r == hi_row else 0.0)
                col_cursor += 1

        # 组分上限约束 → 各追加 u_i 列 (+1)
        for c_name, r_row in ub_rows.items():
            col = col_cursor
            slack_ub[c_name] = col
            for r in range(m):
                rows[r].append(1.0 if r == r_row else 0.0)
            col_cursor += 1

        total_vars = col_cursor

        # ---- (5) 目标函数：最小化总成本 = Σ price_i * x_i ----
        c_vec = [0.0] * total_vars
        for i, comp in enumerate(components):
            c_vec[i] = comp.price

        component_vars: Dict[str, int] = {
            c.name: i for i, c in enumerate(components)
        }

        var_map = VariableMap(
            component_vars=component_vars,
            slack_lower=slack_lower,
            slack_upper=slack_upper,
            slack_ub=slack_ub,
            total_eq_slack=-1,  # 无松弛
            property_order=prop_names,
        )

        meta = {
            "V": V,
            "prop_rows": prop_rows,
            "ub_rows": ub_rows,
            "row_total": row_total,
            "total_vars": total_vars,
        }

        return rows, rhs, c_vec, var_map, meta

    # ------------------------------------------------------------------
    # 阶段 3：解码
    # ------------------------------------------------------------------
    def _decode(
        self,
        sol: SimplexResult,
        components: List[Component],
        spec: ProductSpec,
        prop_names: List[str],
        var_map: VariableMap,
        meta: dict,
    ) -> BlendResult:

        if sol.status == Status.INFEASIBLE:
            # 用冲突行定位
            bad_props = self._diagnose_infeasible(
                sol, components, spec, prop_names, var_map, meta
            )
            return BlendResult(
                success=False,
                message="约束无解：规格过严或组分能力不足。" + (
                    sol.message if sol.message else ""
                ),
                infeasible_properties=bad_props,
                iterations=sol.iterations,
            )
        if sol.status != Status.OPTIMAL:
            return BlendResult(
                success=False,
                message=f"求解失败: {sol.status.value} / {sol.message}",
                iterations=sol.iterations,
            )

        V = meta["V"]
        amounts: Dict[str, float] = {}
        total_amount = 0.0
        for comp in components:
            idx = var_map.component_vars[comp.name]
            v = max(0.0, sol.x[idx])
            amounts[comp.name] = v
            total_amount += v

        # 数值修正：保证加总 = V（小误差归一化）
        if abs(total_amount - V) > self.eps * V and total_amount > 0:
            scale = V / total_amount
            for k in amounts:
                amounts[k] *= scale
            total_amount = V

        # ---- 组分结果 ----
        comp_results: Dict[str, ComponentResult] = {}
        binding: List[str] = []
        total_cost = 0.0
        for comp in components:
            amt = amounts[comp.name]
            frac = amt / V if V > 0 else 0.0
            cost = comp.price * amt
            total_cost += cost
            hit_ub = False
            if comp.name in var_map.slack_ub:
                # 有显式上限约束
                ucol = var_map.slack_ub[comp.name]
                if abs(sol.x[ucol]) <= self.eps * max(1.0, comp.max_amount):
                    hit_ub = True
            else:
                # 上限 ≥ V：看是否接近 V
                if abs(amt - V) <= self.eps * V:
                    hit_ub = True
                elif comp.max_amount < float("inf") and abs(amt - comp.max_amount) <= self.eps * max(1.0, comp.max_amount):
                    hit_ub = True
            if hit_ub:
                binding.append(f"{comp.name}(上限)")
            comp_results[comp.name] = ComponentResult(
                name=comp.name,
                amount=amt,
                fraction=frac,
                cost=cost,
                hits_upper_bound=hit_ub,
                price=comp.price,
            )

        # ---- 指标结果（用实际规则重算，而非 LP 值，保证物理意义正确）----
        prop_results: Dict[str, PropertyResult] = {}
        for name in prop_names:
            rule = get_rule(name)
            lo, hi = spec.bounds.get(name, (None, None))
            vals: List[float] = []
            fracs: List[float] = []
            for comp in components:
                raw = comp.properties.get(name)
                if raw is None:
                    continue
                vals.append(raw)
                fracs.append(amounts[comp.name] / V if V > 0 else 0.0)
            if not vals:
                actual = 0.0
            else:
                actual = rule.backward(
                    sum(rule.forward(v) * f for v, f in zip(vals, fracs))
                )

            m_lo = (actual - lo) if lo is not None else float("inf")
            m_hi = (hi - actual) if hi is not None else float("inf")
            bind_lo = (lo is not None) and (abs(actual - lo) <= max(self.eps, self.eps * abs(lo) + self.eps))
            bind_hi = (hi is not None) and (abs(hi - actual) <= max(self.eps, self.eps * abs(hi) + self.eps))
            if bind_lo:
                binding.append(f"{name}(下限)")
            if bind_hi:
                binding.append(f"{name}(上限)")
            prop_results[name] = PropertyResult(
                name=name, actual_value=actual,
                lower_bound=lo, upper_bound=hi,
                margin_lower=m_lo, margin_upper=m_hi,
                is_binding_lower=bind_lo, is_binding_upper=bind_hi,
            )

        return BlendResult(
            success=True,
            message="",
            total_cost=total_cost,
            components=comp_results,
            properties=prop_results,
            infeasible_properties=[],
            binding_constraints=sorted(set(binding)),
            iterations=sol.iterations,
        )

    # ------------------------------------------------------------------
    # 无解诊断：通过比较人工变量基列识别冲突行
    # ------------------------------------------------------------------
    def _diagnose_infeasible(
        self,
        sol: SimplexResult,
        components: List[Component],
        spec: ProductSpec,
        prop_names: List[str],
        var_map: VariableMap,
        meta: dict,
    ) -> List[str]:
        row_total = meta["row_total"]
        prop_rows = meta["prop_rows"]
        ub_rows = meta["ub_rows"]
        bad: List[str] = []

        n_artificial_start = (
            len(components)
            + len(var_map.slack_lower)
            + len(var_map.slack_upper)
            + len(var_map.slack_ub)
        )
        # basis_cols 中，Phase I 基列若 >= n_artificial_start（或人工变量列），
        # 但因 Phase I 结束时返回的 basis_cols 已被截断为 "若人工列则 -1"，
        # 这里改用 sol.x 的人工列值判读（如果人工列在 x 中的话）
        # 简化：按行的物理含义 + 行号映射推断
        basis_cols = sol.basis_cols
        for i, bc in enumerate(basis_cols):
            if bc == -1:
                # 对应第 i 行约束有冲突（人工变量未出基）
                if i == row_total:
                    bad.append("总量约束")
                    continue
                found = False
                for name, (lr, hr) in prop_rows.items():
                    if i == lr:
                        bad.append(f"{name}(下限过紧)")
                        found = True
                        break
                    if i == hr:
                        bad.append(f"{name}(上限过紧)")
                        found = True
                        break
                if not found:
                    for cname, r in ub_rows.items():
                        if i == r:
                            bad.append(f"{cname}(可用量不足)")
                            found = True
                            break
                if not found:
                    bad.append(f"约束行#{i}")
        # 兜底：若没找到具体行，把所有规格标出来
        if not bad:
            bad = list(spec.bounds.keys())
        return sorted(set(bad))
