"""最小调用示例：一组孔位，从最近邻到 2-opt 再到遗传算法。

从仓库任意位置运行都可以，脚本会自己把仓库根目录加入 sys.path。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from optimizer import (
    Problem, nearest_neighbour, two_opt, genetic_algorithm,
    simulated_annealing, route_length, make_bolt_circle,
)

p = Problem.from_points("flange_10", make_bolt_circle(10, radius=40, center=(60, 60)))
print("算例：%s，%d 个孔位" % (p.name, p.size - 1))

nn = nearest_neighbour(p.D)
print("最近邻        : %8.2f mm" % route_length(nn, p.D))

opt = two_opt(p.D, nn)
print("2-opt         : %8.2f mm" % route_length(opt, p.D))

ga, _ = genetic_algorithm(p.D, np.random.default_rng(7), generations=120)
print("遗传算法      : %8.2f mm" % route_length(ga, p.D))

sa, _ = simulated_annealing(p.D, np.random.default_rng(8), steps=6000)
print("模拟退火      : %8.2f mm" % route_length(sa, p.D))
