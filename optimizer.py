"""
CNC 刀路空行程优化
==================

把「一台机床要依次加工 N 个孔位」抽象成一个带固定起点的旅行商问题：
刀具从换刀点（home）出发，访问每个孔位恰好一次，最后回到换刀点。
目标是让空行程（rapid move）总长最短。

这里不追求 TSP 的精确解，而是实现并对比四类在车间排程里真用得上的方法：

    nearest_neighbour     最近邻构造（最快，作为基线）
    two_opt               2-opt 局部改进（确定性，性价比最高）
    genetic_algorithm     遗传算法（OX 交叉 + 变异 + 精英保留）
    simulated_annealing   模拟退火（随机邻域 + Metropolis 准则）

适用边界
--------
- 只优化「访问顺序」，不做切削参数、进给速度、避障与夹具干涉检查。
- 距离默认为欧氏长度；若现场空行程受轴向耦合或加减速影响，可替换距离矩阵。
- 规模在几十到几百个孔位时启发式足够；上万点位应换专门求解器。

依赖：仅 numpy。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Problem", "route_length", "is_valid_route",
    "nearest_neighbour", "two_opt", "genetic_algorithm",
    "simulated_annealing", "make_bolt_circle", "make_grid",
    "make_random", "build_problems",
]


# ---------------------------------------------------------------------------
# 问题定义
# ---------------------------------------------------------------------------

@dataclass
class Problem:
    """一组孔位及其距离矩阵。index 0 固定为换刀点 home。"""

    name: str
    points: np.ndarray          # (n, 2)，第 0 行是 home
    note: str = ""

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float)
        if self.points.ndim != 2 or self.points.shape[1] != 2:
            raise ValueError("points 必须是 (n, 2) 数组")
        if len(self.points) < 2:
            raise ValueError("至少需要 1 个 home + 1 个孔位")
        diff = self.points[:, None, :] - self.points[None, :, :]
        self.D: np.ndarray = np.sqrt((diff ** 2).sum(axis=2))
        np.fill_diagonal(self.D, 0.0)

    @property
    def size(self) -> int:
        return len(self.points)

    @classmethod
    def from_points(cls, name: str, points: Sequence[Sequence[float]], note: str = "") -> "Problem":
        return cls(name=name, points=np.asarray(points, dtype=float), note=note)


def route_length(order: Sequence[int], D: np.ndarray) -> float:
    """闭合回路总长：home 出发 -> 各孔位 -> 回到 home。"""
    m = len(order)
    return float(sum(D[order[i], order[(i + 1) % m]] for i in range(m)))


def is_valid_route(order: Sequence[int], n: int) -> bool:
    """检查是否为合法访问顺序：home 在首位、每个点恰好出现一次。"""
    o = list(order)
    return (
        len(o) == n
        and o[0] == 0
        and sorted(o) == list(range(n))
    )


def _random_route(n: int, rng: np.random.Generator) -> List[int]:
    return [0] + rng.permutation(np.arange(1, n)).tolist()


# ---------------------------------------------------------------------------
# 1. 最近邻（基线）
# ---------------------------------------------------------------------------

def nearest_neighbour(D: np.ndarray, start: int = 0) -> List[int]:
    """从 start 出发，每步走向最近的未访问点。O(n^2)，结果确定。"""
    n = D.shape[0]
    unvisited = set(range(n))
    unvisited.discard(start)
    order = [start]
    cur = start
    while unvisited:
        nxt = min(unvisited, key=lambda j: (D[cur, j], j))
        order.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    return order


# ---------------------------------------------------------------------------
# 2. 2-opt（确定性局部改进）
# ---------------------------------------------------------------------------

def two_opt(
    D: np.ndarray,
    order: Sequence[int],
    max_passes: int = 60,
    home_fixed: bool = True,
) -> List[int]:
    """
    反复执行「最优改进」的 2-opt 反转，直到没有可缩短的反转。

    对闭合回路，反转 order[i:j+1] 带来的长度变化为

        delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]

    其中 a=order[i-1], b=order[i], c=order[j], d=order[j+1]（下标对 m 取模）。
    delta < 0 才接受，因此结果不会比输入更差。
    """
    o = list(order)
    m = len(o)
    if m < 4:
        return o
    i_lo = 1 if home_fixed else 0
    for _ in range(max_passes):
        best_delta = -1e-9
        best_pair: Optional[Tuple[int, int]] = None
        for i in range(i_lo, m - 1):
            for j in range(i + 1, m):
                a, b = o[i - 1], o[i]
                c, d = o[j], o[(j + 1) % m]
                if a == c or b == d or a == d:
                    continue
                delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
                if delta < best_delta:
                    best_delta, best_pair = delta, (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        o[i:j + 1] = o[i:j + 1][::-1]
    return o


# ---------------------------------------------------------------------------
# 3. 遗传算法
# ---------------------------------------------------------------------------

def _tournament(pop: List[List[int]], fit: Callable[[List[int]], float],
                k: int, rng: np.random.Generator) -> List[int]:
    idx = rng.integers(0, len(pop), size=k)
    return pop[int(idx[np.argmin([fit(pop[t]) for t in idx])])]


def _order_crossover(p1: Sequence[int], p2: Sequence[int],
                     rng: np.random.Generator) -> List[int]:
    """OX 交叉：保留 p1 的一段，其余按 p2 的相对顺序补齐。home 固定在首位。"""
    a, b = list(p1[1:]), list(p2[1:])
    n = len(a)
    i, j = sorted(rng.choice(n, size=2, replace=False).tolist())
    kept = set(a[i:j + 1])
    child: List[Optional[int]] = [None] * n
    child[i:j + 1] = a[i:j + 1]
    fill = [x for x in b if x not in kept]
    it = iter(fill)
    for k in range(n):
        if child[k] is None:
            child[k] = next(it)
    return [0] + [int(x) for x in child]


def _mutate(order: Sequence[int], rng: np.random.Generator) -> List[int]:
    o = list(order)
    n = len(o)
    if rng.random() < 0.5:                      # 段逆转
        i, j = sorted(rng.integers(1, n, size=2).tolist())
        o[i:j + 1] = o[i:j + 1][::-1]
    else:                                       # 两点交换
        i, j = rng.integers(1, n, size=2).tolist()
        o[i], o[j] = o[j], o[i]
    return o


def genetic_algorithm(
    D: np.ndarray,
    rng: np.random.Generator,
    generations: int = 300,
    pop_size: int = 100,
    elite: int = 4,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.3,
    tournament_k: int = 4,
    seed_route: Optional[Sequence[int]] = None,
) -> Tuple[List[int], List[float]]:
    """
    返回 (最优顺序, 每代最优长度的历史)。
    初始种群里注入 seed_route（一般是 2-opt 解），让 GA 从好解出发做全局搜索。
    """
    n = D.shape[0]
    fit: Callable[[List[int]], float] = lambda o: route_length(o, D)
    pop = [_random_route(n, rng) for _ in range(pop_size)]
    if seed_route is not None and is_valid_route(seed_route, n):
        pop[0] = list(seed_route)
    history: List[float] = []

    for _ in range(generations):
        pop.sort(key=fit)
        history.append(fit(pop[0]))
        new_pop = [list(p) for p in pop[:elite]]
        while len(new_pop) < pop_size:
            p1 = _tournament(pop, fit, tournament_k, rng)
            p2 = _tournament(pop, fit, tournament_k, rng)
            if rng.random() < crossover_rate:
                c1 = _order_crossover(p1, p2, rng)
                c2 = _order_crossover(p2, p1, rng)
            else:
                c1, c2 = list(p1), list(p2)
            if rng.random() < mutation_rate:
                c1 = _mutate(c1, rng)
            if rng.random() < mutation_rate:
                c2 = _mutate(c2, rng)
            new_pop.append(c1)
            if len(new_pop) < pop_size:
                new_pop.append(c2)
        pop = new_pop

    pop.sort(key=fit)
    return pop[0], history


# ---------------------------------------------------------------------------
# 4. 模拟退火
# ---------------------------------------------------------------------------

def simulated_annealing(
    D: np.ndarray,
    rng: np.random.Generator,
    steps: int = 20000,
    t0_ratio: float = 0.08,
    t_end_ratio: float = 1e-4,
    warm_start: Optional[Sequence[int]] = None,
    record_every: int = 200,
) -> Tuple[List[int], List[float]]:
    """随机 2-opt 邻域 + 指数降温；返回 (最优顺序, 抽样记录的最优长度)。"""
    n = D.shape[0]
    order = list(warm_start) if warm_start is not None else _random_route(n, rng)
    cur = route_length(order, D)
    best, best_len = list(order), cur
    t0 = max(cur * t0_ratio, 1e-9)
    t_end = max(t0 * t_end_ratio, 1e-12)
    m = len(order)
    history: List[float] = []

    for s in range(steps):
        i, j = sorted(rng.integers(1, m, size=2).tolist())
        if i == j:
            continue
        a, b = order[i - 1], order[i]
        c, d = order[j], order[(j + 1) % m]
        if a == c or b == d or a == d:
            continue
        delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
        T = t0 * (t_end / t0) ** (s / max(steps - 1, 1))
        if delta < 0 or rng.random() < math.exp(-delta / T):
            order[i:j + 1] = order[i:j + 1][::-1]
            cur += delta
            if cur < best_len - 1e-9:
                best_len, best = cur, list(order)
        if s % record_every == 0:
            history.append(best_len)

    history.append(best_len)
    return best, history


# ---------------------------------------------------------------------------
# 可复现的合成孔位数据集
# ---------------------------------------------------------------------------

def make_bolt_circle(k: int = 8, radius: float = 45.0,
                     center: Tuple[float, float] = (60.0, 60.0),
                     home: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """法兰螺栓孔：k 个孔均布在分布圆上。"""
    pts = [home]
    for i in range(k):
        ang = 2 * math.pi * i / k
        pts.append((center[0] + radius * math.cos(ang),
                    center[1] + radius * math.sin(ang)))
    return np.asarray(pts, dtype=float)


def make_grid(nx: int = 5, ny: int = 4, pitch: float = 20.0,
              origin: Tuple[float, float] = (15.0, 15.0),
              home: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """矩形孔阵列。"""
    pts = [home]
    for r in range(ny):
        for c in range(nx):
            pts.append((origin[0] + c * pitch, origin[1] + r * pitch))
    return np.asarray(pts, dtype=float)


def make_random(n: int = 30, seed: int = 42, span: float = 100.0,
                home: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """随机散布孔位，固定 seed 保证可复现。"""
    rng = np.random.default_rng(seed)
    pts = np.vstack([np.asarray(home, dtype=float),
                     rng.uniform(5.0, span, size=(n, 2))])
    return pts


def build_problems() -> List[Problem]:
    """benchmark 用的三个标准算例。"""
    return [
        Problem.from_points("bolt_circle_8", make_bolt_circle(8),
                            "8 孔法兰分布圆，规则几何"),
        Problem.from_points("grid_5x4", make_grid(5, 4),
                            "5x4 矩形孔阵列"),
        Problem.from_points("random_30", make_random(30, seed=42),
                            "30 个随机散布孔位，seed=42"),
    ]
