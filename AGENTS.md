# ParaLSOpt 调参与维护指南

本文件面向接手实验的 AI 和开发者。优先通过 `least_squares` 的公开参数做对照实验。区分针对一个问题的推荐配置与库的通用默认值。把特定算例的配置放在调用端。

## 先确定目标

1. 从任务中提取初始点、允许的调用数、墙钟时间、可用工作线程、误差定义、噪声和失败标准。未指定时，使用 README 的 Rosenbrock 例子作为回归检查，另在实际目标问题上选择参数。
2. 确认 `fun(x)` 给出完整残差。若文献目标为半平方和，比较阈值时用 `target=2*Phi_tol`。各残差量纲不同，可先按观测标准差归一化，写清加权目标的变化。`x_scale` 只改变参数坐标。
3. 固定问题数据、初值、预算、精度标准和算法种子。先以 `jac="fd", workers=1` 跑基线，记录 `status, nfev, njev, nit, rss, center_rss`。跨算法比较时用相同的真实 forward 计数。目标命中看 `rss <= target`，不要把 `gtol`、`xtol` 的正常结束计成达标。
4. 对昂贵模拟，先用小预算筛选候选，再在完整预算和未参与调参的初值或问题上验证。合成题可先扫下表中的值。它们是建议搜索范围。

## 按症状选择实验

| 观测 | 优先试验 | 诊断依据 |
|---|---|---|
| 不同变量典型变化量差几个数量级 | `x_scale` 设为各变量的典型变化量 | 检查缩放后的步长和半径，再定 `initial_radius` |
| 模型近似线性且重建很贵 | `max_model_uses` 取 1、3、6、10 | 值 1 是每步重建的基线。看重建占比和成功率 |
| 首步就经常拒绝 | `initial_radius` 取 0.1、0.25、0.5，检查残差噪声 | 第一次试步尚未使用割线，优先排查尺度与局部模型 |
| `model_use` 大时才频繁拒绝 | 缩短复用到 2 或 3，试 `max_rejections=1` | 在相同预算下记录额外重建的成本 |
| 步步靠近边界且下降比很高 | 逐级提高 `max_radius` 至 1、2 | 默认上限和初值同为 0.5，限制了早期扩张 |
| 近解处差分不稳定、数值秩跳动 | 对比默认步长、`1e-6`、`1e-4`、`1e-3`，再试 `scheme="central"` | 用同一点重复计算估计噪声。小步长会放大噪声，核查真实残差 |
| 怀疑坐标方向偏差 | 在同一 `diff_step` 下比较 `rotated`、`simplex` 与 `uki1` | 前两种每次重建旋转。`uki1` 固定方向 |
| 想测试对称性或冗余采点 | 比较 `uki2` 和中心差分。试 `simplex` 的 n+1、2(n+1) 点或 `isotropic` 的 2n+1、3n 点 | 固定每批点数时看精度，固定总预算时看达标率 |
| 工作线程翻倍却更慢 | 先固定 BLAS 线程数为 1，计时 `workers=1,2,4,8` | 仅同一批探测点可以并行，串行试步和调度开销仍在 |

`uki1` 和 `uki2` 都只使用各向同性点集。在缩放坐标中，两者的平均二阶矩都是 `h² I/n`，半径 `h=diff_step*max(1,||z||∞)`。没有需要调节的 Kalman 增益、协方差、后验继承或膨胀系数。比较几何时显式传入相同的 `diff_step`，因为正负配对和单边方案的默认步长不同。

## 可直接执行的比较

在仓库根目录、已安装 NumPy 和 pytest 的环境中运行以下命令。

```powershell
python -m pytest -q
python -m examples.rosenbrock --dim 10 --uses 1 --target 1e-6
python -m examples.rosenbrock --dim 10 --uses 6 --target 1e-6
python -m examples.rosenbrock --dim 10 --uses 6 --workers 8 --target 1e-6
```

用以下片段分析实际问题，将 `fun`、`x0` 和 `goal` 替换为目标任务的参数。`model_use=1` 表示用新模型做的第一次试步。

```python
from time import perf_counter
from paralsopt import least_squares

def measure(fun, x0, goal, budget, **options):
    start = perf_counter()
    res = least_squares(fun, x0, target=goal, max_nfev=budget, **options)
    seconds = perf_counter() - start
    first = [r for r in res.history if r.model_use == 1]
    reused = [r for r in res.history if r.model_use > 1]
    def rejection(rows):
        return sum(not r.accepted for r in rows) / len(rows) if rows else None
    return dict(hit=res.rss <= goal, status=res.status, rss=res.rss,
                nfev=res.nfev, rebuilds=res.njev, trials=res.nit,
                probe_calls=res.nfev - 1 - res.nit, seconds=seconds,
                reject_new=rejection(first), reject_reused=rejection(reused))
```

- 对确定性模型，检查相同种子下串行与并行的误差和调用数。随机采点可选同一组种子 0 至 4。计时前预热，固定 BLAS 设置，报告中位数、失败次数及预算。把调参成本和最终验证成本分列。若回调本身运行很久，单独说明。
- 默认先比较达标率，再在达标配置中比较主要成本指标。保留失败记录，另列失败时的最佳 RSS。调用数和真实耗时分别报告。并行轮数估算不能代替计时。
- 若模拟有输入约束或不支持并发，先在调用方处理参数化和线程安全。探测点不受信赖域半径硬裁剪。不要直接裁剪输入却沿用旧位移拟合。

## 修改位置与回归检查

| 文件 | 职责 |
|---|---|
| `paralsopt/_solver.py` | 公开参数、单次求解状态、重建时机、接受判据、回调与终止 |
| `paralsopt/_types.py` | 信赖域选项和记录结构 |
| `paralsopt/_jacobian.py` | 点集、实际浮点位移上的差商和最小二乘回归 |
| `paralsopt/_trust_region.py` | SVD、球面乘子与 Broyden 更新 |
| `paralsopt/_evaluate.py` | 线程池、输入副本、真实调用计数与历史最佳值 |
| `tests/` | 采点矩、秩亏、KKT、拒步复用、停止条件与预算边界 |

保持中心残差与实际中心对应。接受和拒绝产生的割线都要从试步前的中心计算。每次试步只计一次 forward，部分采样批次也计入预算。用新模型复核旧模型报告的平稳性。改变接口、默认值或算法后，补对应测试，运行上述对照，同步 README、报告中的公式和实测表格。在 `Report` 目录用 XeLaTeX 编译两遍，检查页码、图表和公式。
