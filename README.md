# ParaLSOpt

求解实数、无约束、稠密的非线性最小二乘问题。给定残差函数 `fun(x)`，求解器最小化残差平方和 `RSS = sum(fun(x)**2)`。每次重建可以并行计算一批探测点。接下来优先用试步已经得到的残差做 Broyden 秩一修正，减少重建次数。

**默认组合**为前向坐标差分、球形信赖域 Gauss–Newton 步、割线复用。六种采点方式共用同一套选步规则。UKI-1 和 UKI-2 只提供各向同性的点集，整个包不计算 Kalman 增益或后验协方差。

## 快速开始

需要 Python 3.10 及以上和 NumPy 1.23 及以上。在项目根目录运行以下命令。已经安装 NumPy 时，可直接运行示例。

```powershell
python -m pip install -e .
python -m examples.rosenbrock
python -m examples.rosenbrock --dim 20 --workers 8 --target 1e-6
```

下面求解从零出发的 10 维 Rosenbrock 问题。返回 18 项原始残差，使局部模型能利用各分量的变化。

```python
import numpy as np
from paralsopt import least_squares

def residual(x):
    return np.concatenate((10 * (x[1:] - x[:-1]**2), 1 - x[:-1]))

res = least_squares(residual, np.zeros(10), target=1e-6, max_nfev=5000)
print(res.status, res.rss, res.nfev, res.njev, res.nit)
print(res.x)
```

`x0` 是非空一维数组。`fun` 接收原始单位的参数副本，返回有限实标量或固定长度的一维残差。直接返回目标函数 `Phi` 会使求解器最小化 `Phi**2`。仅有非负目标值时，可返回 `sqrt(2*Phi)`，此时 `RSS=2*Phi`，Jacobian 秩最多为 1。输入形状错误、非有限残差和模型异常会中断求解并抛出异常。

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

## 参数与返回值

- `x_scale=1.0` 可改为每个变量的典型正尺度。用 `z=x/x_scale` 拟合和限步。`diff_step` 取正的相对步长。`fd` 的步长大小为 `diff_step * max(1, abs(z[i]))`，其余五种使用共同半径 `diff_step * max(1, max(abs(z)))`。默认 `None` 时，中心配对取双精度机器精度的立方根，其他方法取平方根。含噪模型建议先试更大的步长。
- `max_model_uses=6` 包含新模型的首次试步。设为 1 即每步重建。`max_rejections=2` 表示同一模型连续拒步达到两次也重建。拒步的残差信息仍可修正模型，中心保持原位。
- `TrustRegionOptions()` 默认初始和最大半径均为 0.5，最小半径为 1e-10。实际下降为正且下降比至少 0.1 时接受。拒步或比值低于 0.25 时半径减半。比值大于 0.7 且步长达到半径的 80% 时，半径加倍至上限。完整参数见[算法报告](Report/ParaLSOpt.pdf)。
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
```

示例默认 10 维，零初值，目标 RSS 为 1e-6。`--uses 1` 可作为关闭复用的对照。算法、伪代码、调参说明和实验见 [PDF](Report/ParaLSOpt.pdf) 与 [LaTeX 源码](Report/ParaLSOpt.tex)。在 `Report` 目录连续执行两次 `xelatex -halt-on-error ParaLSOpt.tex` 即可重建 PDF，需要含 ctex 和 Fandol 的 TeX 发行版。面向 AI 的诊断与调参流程见 [AGENTS.md](AGENTS.md)。
