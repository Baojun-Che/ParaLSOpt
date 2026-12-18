# ParaLSOpt

求解无约束或带盒约束的稠密非线性最小二乘问题。给定残差函数 `fun(x)`，求解器最小化残差平方和 `RSS = sum(fun(x)**2)`。每次重建可以并行计算一批探测点。接下来优先用试步已经得到的残差做 Broyden 秩一修正，减少重建次数。

**默认组合**为前向坐标差分、球形信赖域 Gauss–Newton 步、割线复用。六种采点方式共用同一套选步规则。UKI-1 和 UKI-2 只提供各向同性的点集，整个包不计算 Kalman 增益或后验协方差。

## 快速开始

需要 Python 3.10 及以上和 NumPy 1.23 及以上。

下面求解从零出发的 10 维 Rosenbrock 问题。

```python
import numpy as np
from paralsopt import least_squares

def residual(x):
    return np.concatenate((10 * (x[1:] - x[:-1]**2), 1 - x[:-1]))

x0 = np.zeros(10)
res = least_squares(         # res 保存求解结果和迭代记录
    residual,                # 残差函数，求解器最小化各项残差的平方和（RSS）
    x0,                      # 搜索起点
    target=1e-6,             # 最佳 RSS 不高于此值时达标
    max_nfev=5000,           # 残差函数的总调用上限，含初值、探测点和试步
    bounds=(-10.0, np.inf),  # 每个参数的下界为 -10，无上界
    workers=4,               # 重建雅可比矩阵时，最多用 4 个线程并行计算探测点
)

print(res.status)  # 停止原因，例如 "target" 表示已达标
print(res.x)       # 所有已评估点中 RSS 最小的参数向量
print(
    res.rss,   # res.x 处的残差平方和
    res.nfev,  # 残差函数的实际调用总数
    res.njev,  # 成功构建雅可比矩阵的次数，含首次建模
    res.nit,   # 实际评估的试步次数，含被拒绝的试步
)
```

`x0` 是非空一维数组。`fun` 接收原始单位的参数副本，返回有限实标量或固定长度的一维残差。直接返回目标函数 `Phi` 会使求解器最小化 `Phi**2`。仅有非负目标值时，可返回 `sqrt(2*Phi)`，此时 `RSS=2*Phi`，Jacobian 秩最多为 1。输入形状错误、非有限残差和模型异常会中断求解并抛出异常。

## 盒约束与自动半径

```python
from paralsopt import TrustRegionOptions

out = least_squares(
    residual, np.zeros(10), bounds=(0.0, 2.0), workers=4,
    trust_region=TrustRegionOptions(max_radius_factor=10),
)
```

`bounds=(lb, ub)` 在原参数单位中给定。上下界各自可用标量或与 `x0` 同形的一维数组，单侧无界用 `-np.inf` 或 `np.inf`。要求各坐标满足 `lb < ub`，初值可以在边界上。省略 `bounds` 即无约束。

越界的坐标按镜面反射折回区间，跨过多条边界也能处理。若反射令差分点重合，改用可行单侧采点。试步越界时，先在模型上比较反射点和沿可行负梯度方向的候选点，只实测预测下降更大的一个。建模、预测、割线和步长都用实际可行位移。位于边界且负梯度朝外的分量在求步和梯度检查时置零。

令 `z0 = x0 / x_scale`。自动初始半径为 `0.1 * max(1, max(abs(z0)))`，再限制到最窄有限区间在缩放坐标中的半宽以内。自动最大半径按初始半径的倍数给出。

| `max_radius_factor` | 适用情形 |
|---:|---|
| 1 | 只允许收缩和恢复到初始半径，可用来比较扩张的作用 |
| 10（默认） | 允许连续成功的贴边试步扩大搜索范围 |
| 100 | 初值较远且模型在较大范围内可靠时可试，注意检查拒步数 |

`initial_radius` 和 `max_radius` 默认均为 `None`。显式指定初始值会替代自动公式，显式最大值优先于倍数，且会限制自动初始值。复现报告中的旧算例请传 `TrustRegionOptions(initial_radius=0.5, max_radius=0.5)`，命令行使用 `--initial-radius 0.5 --max-radius 0.5`。

## 切换 Jacobian 重建方法

`n` 为参数维度。表中的调用数不含已缓存的中心。每个试步另用 1 次调用，拒步也计入。

| `jac` | 采点方式 | 每次重建的新调用 | 可调选项 |
|---|---|---:|---|
| `"fd"`（默认） | 沿坐标轴，按各坐标分别缩放 | n 或 2n | `scheme`、`diff_step` |
| `"rotated"` | 每次重建随机旋转一组正交轴 | n 或 2n | `scheme`、`diff_step`、`seed` |
| `"simplex"` | 一组或多组独立旋转的正单纯形 | 默认 n+1 | `samples` 为 n+1 的正整数倍 |
| `"isotropic"` | 球面上独立均匀随机方向 | 默认 2n+1 | `samples >= n` |
| `"uki1"` | 固定方向的等半径正单纯形 | n+1 | `diff_step` |
| `"uki2"` | 固定的正负坐标轴点 | 2n | `diff_step` |

`scheme="forward"` 为默认值，只有 `fd` 和 `rotated` 可切换到 `"central"`。`uki2` 自带正负配对。`seed=0` 固定三种随机采点的序列。`seed=None` 允许每次运行不同。以下示例接续上面的 `residual`。

```python
from paralsopt import TrustRegionOptions

tr = TrustRegionOptions(initial_radius=0.25, max_radius=1.0)
res = least_squares(
    residual, np.zeros(10), jac="simplex", samples=22, seed=7,
    trust_region=tr, max_model_uses=4, max_rejections=2, workers=8,
)
for row in res.history[:3]:
    print(row.model_id, row.model_use, row.ratio, row.accepted, row.next_radius)

# 两种无迹点集使用相同的几何半径，便于比较
for method in ("uki1", "uki2"):
    out = least_squares(residual, np.zeros(10), jac=method, diff_step=1e-4)
    print(method, out.status, out.rss, out.nfev)
```

## 何时重建雅可比矩阵

默认使用 `max_model_uses="guarded"`，每 6 次试步做一次双项检查，通过后继续复用。要固定每批最多试 6 步，显式传入 `max_model_uses=6`。下面的例子接续上面的 `residual`。

```python
for mode in (6, "adaptive", "guarded"):
    out = least_squares(residual, np.zeros(10), max_model_uses=mode, target=1e-6)
    print(mode, out.status, out.nfev, out.njev, out.nit)
    for d in out.reuse_decisions:
        print(d.nfev, d.model_id, d.model_use, d.directional, d.tangent, d.extended)
```

| `max_model_uses` | 重建依据 | 10 维示例的调用数 / 重建数 / 试步数 |
|---|---|---:|
| 正整数，例取 `6` | 用满指定次数即重建。`1` 表示每步重建 | 129 / 8 / 48 |
| `"adaptive"` | 每 6 步检查最新割线修正对下一步预测下降的影响 | 84 / 1 / 73 |
| `"guarded"`（默认） | 同时检查相对上次完整建模，垂直于候选步的斜率变化 | 84 / 1 / 73 |

两种自适应策略都在评估候选点前检查。用预测下降量乘以 `1 - trust_region.accept` 得到接受余量。各项分数以它为单位，任一项超过 1 就重建，否则允许再试 6 步。两种检查均不调用 `fun`。决定重建时已经求过一次会被丢弃的局部子问题。`guarded` 还保留上次完整建模的矩阵。公式和算例见[算法报告第 7 页](Report/ParaLSOpt.pdf#page=7)。

`out.reuse_decisions` 只记录实际执行的检查。`model_use` 是本模型已经试过的总步数，续用后继续递增。`score` 为所用分数的最大值，`extended` 记录是否续用。单项检查的 `tangent` 为 `None`。连续拒步上限和新模型复核平稳性的规则优先。例中省去 7 次重建，同时多做 25 个试步，净省 45 次调用。

## 参数与返回值

- `x_scale=1.0` 可改为每个变量的典型正尺度。用 `z=x/x_scale` 拟合和限步。`diff_step` 取正的相对步长。`fd` 的步长大小为 `diff_step * max(1, abs(z[i]))`，其余五种使用共同半径 `diff_step * max(1, max(abs(z)))`。默认 `None` 时，中心配对取双精度机器精度的立方根，其他方法取平方根。含噪模型建议先试更大的步长。
- `max_model_uses` 包含新模型的首次试步。`max_rejections=2` 表示同一模型连续拒步达到两次也重建。拒步的残差信息仍可修正模型，中心保持原位。
- `TrustRegionOptions()` 自动选择初始和最大半径，最小半径默认 1e-10，极窄区间会降低下限至自动初始值。实际下降为正且下降比至少 0.1 时接受。拒步或比值低于 0.25 时半径减半。比值大于 0.7 且步长达到半径的 80% 时，半径加倍至上限。完整参数见[算法报告](Report/ParaLSOpt.pdf)。
- `workers=1` 串行执行。大于 1 时，通过线程池并行执行同一次重建中的探测点。残差函数必须能安全并发调用。对很便宜的函数，串行通常更合适。多线程 BLAS 与外层线程共用 CPU，计时前建议先测单线程 BLAS。
- `max_nfev=5000` 是严格的总调用上限，含初始点。剩余预算不足时仅评估计划点集的前缀。已提交的一批全部计数，整批结束后检查 `target=1e-12`。`gtol=1e-8` 和 `xtol=1e-12` 分别检查新模型的梯度和步长。任一容差或目标可单独设为 `None`。
- `callback=None` 可替换为函数 `callback(row)`，在每次试步后调用，返回 `True` 可提前结束。`res.history` 的每一行是 `Iteration`，记录模型编号、使用次数、半径、秩、步长、下降比、是否接受、中心及历史最佳 RSS 等。仅在采样时停止不会新增试步行。
- `res.x / fun / rss` 对应所有已计算点中的最佳点，含探测点与被拒试步。`res.center / center_fun / center_rss` 对应最终接受中心。`nfev`、`njev`、`nit` 分别是残差调用数、完成的重建数和试步次数。
- `success=True` 包括 `target`、`gtol` 和 `xtol`。要求达到给定误差时请直接检查 `res.rss <= target`。其余状态为 `max_nfev`、`callback`、`min_radius`、`numerical`，说明见 `res.message`。

## 复现与维护

```powershell
python -m pip install -e ".[test]"
python -m pytest -q
python -m examples.rosenbrock --uses 1
python -m examples.rosenbrock --uses 6
python -m examples.rosenbrock --uses guarded
```

示例默认 10 维，零初值，目标 RSS 为 1e-6。`--uses 1` 可作为关闭复用的对照。算法、伪代码、调参说明和实验见 [PDF](Report/ParaLSOpt.pdf) 与 [LaTeX 源码](Report/ParaLSOpt.tex)。在 `Report` 目录连续执行两次 `xelatex -halt-on-error ParaLSOpt.tex` 即可重建 PDF，需要含 ctex 和 Fandol 的 TeX 发行版。面向 AI 的诊断与调参流程见 [AGENTS.md](AGENTS.md)。
