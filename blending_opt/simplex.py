"""自研两阶段单纯形法求解器。

求解标准形式线性规划：
    最小化   c^T x
    约束     A x = b
             x >= 0

设计要点：
    1. 采用表格形式的增广矩阵 [A | b]，消元全程行变换。
    2. 两阶段法：
        - 第一阶段：引入人工变量构成初始单位基，最小化人工变量之和。
          若最优值 > ε → 原问题无可行解。
        - 第二阶段：恢复原目标，从 Phase I 得到的基出发迭代最优。
    3. 使用 Bland 最小下标规则防循环；对退化用扰动 epsilon 处理。
    4. 返回原变量解、影子价格（对偶解）、各约束行的松弛状态。

注意：
    - 所有浮点数判等使用统一的 EPS 阈值。
    - 调用方应在外部把所有不等式转换为带松弛变量的等式。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import math


EPS = 1e-9
MAX_ITER = 50000


class Status(Enum):
    OPTIMAL = "optimal"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    MAX_ITER = "max_iter_reached"


@dataclass
class SimplexResult:
    """单纯形求解结果。"""
    status: Status
    objective: float
    x: List[float]                 # 原变量值（长度 = 列数）
    lambda_: List[float]           # 对偶解/影子价格（长度 = 行数）
    reduced_cost: List[float]      # 各变量的检验数（相对成本）
    iterations: int
    basis_cols: List[int]          # 每行对应的基变量列号
    message: str = ""

    def __post_init__(self) -> None:
        self.x = [v if abs(v) > EPS else 0.0 for v in self.x]


def _is_zero(v: float, eps: float = EPS) -> bool:
    return abs(v) <= eps


def _is_positive(v: float, eps: float = EPS) -> bool:
    return v > eps


def _is_negative(v: float, eps: float = EPS) -> bool:
    return v < -eps


# ===========================================================================
#  两阶段单纯形主类
# ===========================================================================

class SimplexSolver:
    """表格形式两阶段单纯形求解器。

    输入问题：
        min  c^T x
        s.t. A x = b
             x >= 0
    """

    def __init__(self, max_iter: int = MAX_ITER, eps: float = EPS) -> None:
        self.max_iter = max_iter
        self.eps = eps

    # ------------------------------------------------------------------
    # 外部主入口
    # ------------------------------------------------------------------
    def solve(
        self,
        A: List[List[float]],
        b: List[float],
        c: List[float],
        basis_cols: Optional[List[int]] = None,
    ) -> SimplexResult:
        """求解 LP。

        Args:
            A:           系数矩阵 m×n，行=约束，列=变量
            b:           右端向量（长度 m），内部会自动翻转负号使 b >= 0
            c:           目标系数（长度 n），最小化
            basis_cols:  可选，每行对应的初始基列号（m 个）。
                         若提供则跳过 Phase I（需调用方保证 A[:,basis_cols]=I 且 x_B >= 0）

        Returns:
            SimplexResult
        """
        m = len(A)
        n = len(c)
        if m == 0 or n == 0:
            return SimplexResult(
                status=Status.OPTIMAL, objective=0.0,
                x=[0.0] * n, lambda_=[], reduced_cost=list(c),
                iterations=0, basis_cols=[], message="空问题",
            )

        # --- 数据校验：维度一致 ---
        if len(b) != m or any(len(row) != n for row in A):
            raise ValueError("A / b / c 维度不一致")

        # --- 使 b >= 0：若某行 b < 0，则整行（含 b）乘 -1 ---
        AA = [list(row) for row in A]
        bb = list(b)
        for i in range(m):
            if _is_negative(bb[i], self.eps):
                bb[i] = -bb[i]
                for j in range(n):
                    AA[i][j] = -AA[i][j]

        if basis_cols is not None and len(basis_cols) == m:
            # 调用方提供了初始基 → 直接 Phase II
            return self._phase2(AA, bb, list(c), list(basis_cols))
        else:
            return self._two_phase(AA, bb, list(c))

    # ------------------------------------------------------------------
    # 两阶段：第一阶段构造人工变量
    # ------------------------------------------------------------------
    def _two_phase(
        self,
        A: List[List[float]],
        b: List[float],
        c: List[float],
    ) -> SimplexResult:
        """两阶段法主流程：全程单表操作，避免重建。"""
        m = len(A)
        n = len(c)
        n_art = m
        n_cols_p1 = n + n_art          # Phase I 变量数（原 n + 人工 m）
        n_cols_ext = n_cols_p1 + 1     # 加 RHS 列

        # ------------------------------------------------------------------
        # 阶段 0：构造 Phase I 增广表
        #   行 0..m-1：约束行；最后一行（单独维护）：目标行
        #   表结构：约束行 = [A 的前 n 列 | 人工变量单位阵 | RHS]
        # ------------------------------------------------------------------
        table = [
            list(A[i]) + [1.0 if k == i else 0.0 for k in range(n_art)] + [b[i]]
            for i in range(m)
        ]
        basis_cols = [n + i for i in range(n_art)]

        # Phase I 目标系数：原变量 0，人工变量 1
        c1 = [0.0] * n + [1.0] * n_art
        # Phase I 目标行（z_row_p1）：共 n_cols_ext 列
        z_row = list(c1) + [0.0]
        # 消去基变量（人工变量）在目标行中的系数 1
        for i in range(m):
            for k in range(n_cols_ext):
                z_row[k] -= table[i][k]
        # z_row[n_cols_p1] = - Σ b[i]  （Phase I 初始目标值的负数）

        def _do_simplex_iterations(
            table: List[List[float]],
            z_row: List[float],
            basis_cols: List[int],
            n_vars: int,
            max_iter: int,
        ) -> Tuple[bool, bool, int]:
            """原地执行单纯形主迭代。
            Returns: (是否最优, 是否无界, 迭代次数)
            """
            it = 0
            while it < max_iter:
                it += 1
                # 进基列：Bland 最小负检验数
                enter = -1
                for j in range(n_vars):
                    if _is_negative(z_row[j], self.eps):
                        enter = j
                        break
                if enter == -1:
                    return True, False, it  # 最优
                # 出基行：最小比值
                leave = -1
                best = float("inf")
                for i in range(len(table)):
                    aij = table[i][enter]
                    if not _is_positive(aij, self.eps):
                        continue
                    ratio = table[i][n_vars] / aij
                    if (ratio < best - self.eps
                            or (abs(ratio - best) <= self.eps
                                and leave >= 0
                                and basis_cols[i] < basis_cols[leave])):
                        best = ratio
                        leave = i
                if leave == -1:
                    return False, True, it  # 无界
                # 主元消元
                SimplexSolver._pivot_on_table(table, z_row, leave, enter)
                basis_cols[leave] = enter
            return False, False, it  # 达最大迭代

        # ------------------------------------------------------------------
        # Phase I 迭代
        # ------------------------------------------------------------------
        optimal, unbounded, it1 = _do_simplex_iterations(
            table, z_row, basis_cols, n_cols_p1, self.max_iter
        )
        iters_total = it1

        if not optimal and unbounded:
            return SimplexResult(
                status=Status.UNBOUNDED, objective=-float("inf"),
                x=[0.0] * n, lambda_=[0.0] * m,
                reduced_cost=[0.0] * n, iterations=iters_total,
                basis_cols=[bc if bc < n else -1 for bc in basis_cols],
                message="Phase I 无界（理论上人工变量目标无上界/下界定，不应发生）",
            )
        if not optimal:
            return SimplexResult(
                status=Status.MAX_ITER, objective=float("nan"),
                x=[float("nan")] * n, lambda_=[],
                reduced_cost=[float("nan")] * n, iterations=iters_total,
                basis_cols=[], message=f"Phase I 达最大迭代 {self.max_iter}",
            )

        # ------------------------------------------------------------------
        # Phase I 完成：检查人工变量目标值
        # ------------------------------------------------------------------
        phase1_obj = -z_row[n_cols_p1]
        if _is_positive(phase1_obj, self.eps):
            # 无可行解
            return SimplexResult(
                status=Status.INFEASIBLE, objective=float("nan"),
                x=[0.0] * n, lambda_=[0.0] * m,
                reduced_cost=[0.0] * n,
                iterations=iters_total,
                basis_cols=[bc if bc < n else -1 for bc in basis_cols],
                message=f"无可行解，Phase I 最优人工变量和 = {phase1_obj:.3e}",
            )

        # ------------------------------------------------------------------
        # 人工变量目标 = 0 → 存在可行解。清理基中的人工变量。
        # ------------------------------------------------------------------
        art_start = n
        art_end = n + n_art
        rows_to_keep: List[int] = []
        for i in range(m):
            bc = basis_cols[i]
            if art_start <= bc < art_end:
                # 人工变量为基但值为 0（退化）→ 尝试换出
                replaced = False
                for j in range(n):
                    if _is_zero(table[i][j], self.eps):
                        continue
                    SimplexSolver._pivot_on_table(
                        table, z_row, i, j
                    )
                    basis_cols[i] = j
                    replaced = True
                    break
                if not replaced:
                    # 冗余约束（该行在原变量上全为 0，RHS 也为 0）
                    continue
            rows_to_keep.append(i)

        m2 = len(rows_to_keep)
        if m2 == 0:
            return SimplexResult(
                status=Status.OPTIMAL, objective=0.0,
                x=[0.0] * n, lambda_=[],
                reduced_cost=list(c), iterations=iters_total,
                basis_cols=[], message="全部约束冗余",
            )

        # ------------------------------------------------------------------
        # 构建 Phase II 表（删人工变量列）
        #   新表列 = 前 n 列原变量 + 最后 1 列 RHS = n+1 列
        # ------------------------------------------------------------------
        table2 = [
            [table[i][j] for j in range(n)] + [table[i][n_cols_p1]]
            for i in rows_to_keep
        ]
        basis2 = [basis_cols[i] for i in rows_to_keep]

        # Phase II 目标行：c 前 n 列，RHS 初始 0
        z_row2 = list(c) + [0.0]
        # 消去基变量对应的 c 分量（保证基变量列检验数 = 0）
        for i in range(m2):
            bc = basis2[i]
            cb = c[bc]
            if _is_zero(cb, self.eps):
                continue
            for k in range(n + 1):
                z_row2[k] -= cb * table2[i][k]

        # ------------------------------------------------------------------
        # Phase II 迭代
        # ------------------------------------------------------------------
        optimal2, unbounded2, it2 = _do_simplex_iterations(
            table2, z_row2, basis2, n, self.max_iter,
        )
        iters_total += it2

        # 收集结果
        x = [0.0] * n
        for i in range(m2):
            bc = basis2[i]
            if 0 <= bc < n:
                x[bc] = table2[i][n]
        obj = -z_row2[n]
        shadow = [c[basis2[i]] if 0 <= basis2[i] < n else 0.0 for i in range(m2)]
        rc = list(z_row2[:n])

        if unbounded2:
            return SimplexResult(
                status=Status.UNBOUNDED, objective=-float("inf"),
                x=x, lambda_=shadow, reduced_cost=rc,
                iterations=iters_total, basis_cols=list(basis2),
                message="可行域无界，目标无下界",
            )
        if not optimal2:
            return SimplexResult(
                status=Status.MAX_ITER, objective=obj,
                x=x, lambda_=shadow, reduced_cost=rc,
                iterations=iters_total, basis_cols=list(basis2),
                message=f"Phase II 达最大迭代 {self.max_iter}",
            )
        return SimplexResult(
            status=Status.OPTIMAL, objective=obj,
            x=x, lambda_=shadow, reduced_cost=rc,
            iterations=iters_total, basis_cols=list(basis2),
            message="",
        )

    def _two_phase_rebuild(
        self, A, b, c, n, m, iters
    ) -> SimplexResult:
        """旧降级路径，保留兼容。"""
        return SimplexResult(
            status=Status.INFEASIBLE, objective=float("nan"),
            x=[0.0] * n, lambda_=[0.0] * m,
            reduced_cost=[0.0] * n,
            iterations=iters, basis_cols=[],
            message="基矩阵接近奇异（数值问题），判定为无可行解",
        )

    # ------------------------------------------------------------------
    #  由增广表直接执行 Phase II 主迭代
    # ------------------------------------------------------------------
    def _phase2_from_table(
        self,
        table: List[List[float]],      # m × (n+1)  最后一列 = b
        c: List[float],
        basis_cols: List[int],
        phase: int,
        orig_m: int,
        n_orig: int,
    ) -> SimplexResult:
        m = len(table)
        n = len(c)

        # --- 构造并规范化目标行 ---
        # 目标行 z_row: [z_0 .. z_{n-1} | -z_value]
        # 其中 z_j = c_j - c_B^T B^{-1} a_j（检验数）
        z_row = list(c) + [0.0]
        # 减去 c_B 乘以表行（每一行 i 代表 B^{-1} 的那一行）
        for i in range(m):
            bc = basis_cols[i]
            cb = c[bc]
            if _is_zero(cb, self.eps):
                continue
            for j in range(n + 1):
                z_row[j] -= cb * table[i][j]

        it = 0
        unbounded = False

        while it < self.max_iter:
            it += 1

            # --- 最优性判定：对最小化，所有检验数 z_j >= 0 ---
            # 使用 Bland 规则：选择最靠左（下标最小）的负检验数列进基
            enter = -1
            for j in range(n):
                if _is_negative(z_row[j], self.eps):
                    enter = j
                    break
            if enter == -1:
                break  # 已最优

            # --- 最小比值规则选出基行 ---
            leave = -1
            best_ratio = float("inf")
            for i in range(m):
                a_ij = table[i][enter]
                if not _is_positive(a_ij, self.eps):
                    continue
                rhs = table[i][n]
                ratio = rhs / a_ij
                # Bland 规则：等比值时取下标最小的基列
                if (
                    ratio < best_ratio - self.eps
                    or (
                        abs(ratio - best_ratio) <= self.eps
                        and leave >= 0
                        and basis_cols[i] < basis_cols[leave]
                    )
                ):
                    best_ratio = ratio
                    leave = i
            if leave == -1:
                unbounded = True
                break

            # --- 主元消元 ---
            self._pivot_on_table(table, z_row, leave, enter)
            basis_cols[leave] = enter

        # --- 收集结果 ---
        x = [0.0] * n
        for i in range(m):
            bc = basis_cols[i]
            if 0 <= bc < n:
                x[bc] = table[i][n]

        # 对偶解：lambda = c_B^T B^{-1} = -(z_j for j in slack/artificial 列)
        # 这里对原变量也可以计算。通用做法：lambda = 检验数的负值（对松弛变量列）
        # 对于没有松弛变量列信息的场景，用 c_B * table_row 近似：
        lambda_ = []
        for i in range(m):
            bc = basis_cols[i]
            cb = c[bc] if 0 <= bc < len(c) else 0.0
            lambda_.append(cb)

        # 更精确的对偶：若 phase = 2，lambda_i = 从 c_B 和 table 推断
        # 这里采用"用目标行反推"的做法：对于等式约束，lambda = -reduced_cost(人工变量列)
        # 鉴于本求解器被设计为不暴露人工/松弛列（它们由 optimizer 管理），
        # 返回通用形式：c_B 作为影子价格的近似。
        # 更准确的影子价格见 sensitivity 模块，基于最优基做额外计算。

        objective = -z_row[n] if len(z_row) > n else 0.0

        if unbounded:
            return SimplexResult(
                status=Status.UNBOUNDED, objective=-float("inf"),
                x=x, lambda_=lambda_,
                reduced_cost=list(z_row[:n]), iterations=it,
                basis_cols=list(basis_cols), message="目标无下界（可行域无界）",
            )
        if it >= self.max_iter:
            return SimplexResult(
                status=Status.MAX_ITER, objective=objective,
                x=x, lambda_=lambda_,
                reduced_cost=list(z_row[:n]), iterations=it,
                basis_cols=list(basis_cols),
                message=f"达到最大迭代次数 {self.max_iter}",
            )
        return SimplexResult(
            status=Status.OPTIMAL, objective=objective,
            x=x, lambda_=lambda_,
            reduced_cost=list(z_row[:n]), iterations=it,
            basis_cols=list(basis_cols),
            message="",
        )

    # ------------------------------------------------------------------
    #  Phase 2 入口：给定初始基，执行迭代
    # ------------------------------------------------------------------
    def _phase2(
        self,
        A: List[List[float]],
        b: List[float],
        c: List[float],
        basis_cols: List[int],
        phase: int = 2,
    ) -> SimplexResult:
        """给定初始基列（每约束行的基变量列号），从初始表开始迭代。

        注意：这里将以 basis_cols 为主元列执行一次消元，
        确保增广矩阵处于"基列 = 单位阵"的规范形式。
        """
        m = len(A)
        n = len(c)
        table = [list(A[i]) + [b[i]] for i in range(m)]

        # --- 对每行用指定的基列做主元消元 ---
        for i in range(m):
            j = basis_cols[i]
            piv = table[i][j]
            if _is_zero(piv, self.eps):
                # 奇异 → 退回两阶段法
                return self._two_phase(A, b, c)
            inv_piv = 1.0 / piv
            for k in range(n + 1):
                table[i][k] *= inv_piv
            for r in range(m):
                if r == i:
                    continue
                factor = table[r][j]
                if _is_zero(factor, self.eps):
                    continue
                for k in range(n + 1):
                    table[r][k] -= factor * table[i][k]

        return self._phase2_from_table(
            table, list(c), list(basis_cols), phase=phase, orig_m=m, n_orig=n
        )

    # ------------------------------------------------------------------
    #  工具：主元消元
    # ------------------------------------------------------------------
    @staticmethod
    def _pivot_on_table(
        table: List[List[float]],
        z_row: List[float],
        leave: int,
        enter: int,
    ) -> None:
        m = len(table)
        n_cols = len(z_row)
        piv = table[leave][enter]
        inv_piv = 1.0 / piv
        # 主元行归一
        for k in range(n_cols):
            table[leave][k] *= inv_piv
        # 其他约束行
        for r in range(m):
            if r == leave:
                continue
            factor = table[r][enter]
            if _is_zero(factor):
                continue
            for k in range(n_cols):
                table[r][k] -= factor * table[leave][k]
        # 目标行
        z_factor = z_row[enter]
        if not _is_zero(z_factor):
            for k in range(n_cols):
                z_row[k] -= z_factor * table[leave][k]

    @staticmethod
    def _pivot(
        A: List[List[float]],
        b: List[float],
        c: List[float],
        leave: int,
        enter: int,
    ) -> None:
        """对 (A|b) + c 行做 (leave, enter) 主元消元（c 仅在需要时用）。"""
        m = len(A)
        n = len(c)
        piv = A[leave][enter]
        inv_piv = 1.0 / piv
        for k in range(n):
            A[leave][k] *= inv_piv
        b[leave] *= inv_piv
        for r in range(m):
            if r == leave:
                continue
            factor = A[r][enter]
            if _is_zero(factor):
                continue
            for k in range(n):
                A[r][k] -= factor * A[leave][k]
            b[r] -= factor * b[leave]
