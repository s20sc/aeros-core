# 距离托盘还差 5 厘米，要松手吗？

[English](OFFLINE-PICK-PLACE.md)

机械臂回复已接收移动指令。托盘在 500 毫米处，另一条测量记录显示手腕只到了 450 毫米。允许误差为 10 毫米。运行下面的第二个场景，可以看到核心在哪一步拦住了松手。

## 在本机复现

在代码仓或示例解压后的根目录，使用 macOS 或 Linux 上的 Python 3.11 及以上版本，逐条执行。如果使用更新版本，请将 `python3.11` 换成相应命令。示例只依赖标准库，需要允许创建本地子进程和本机套接字对。

```sh
PYTHONPATH=src python3.11 -S -m aeros.offline success
PYTHONPATH=src python3.11 -S -m aeros.offline release-miss
PYTHONPATH=src python3.11 -S -m aeros.offline hang
PYTHONPATH=src python3.11 -S -m unittest discover -s tests/offline -v
```

第一条返回 0。第二、三条是反例，按设计返回 1 并输出 JSON。参数错误或账本不可用时返回 2。第二个场景的 `commands` 和 `acknowledged` 中都只有接近、抓取、搬运三条，最后一次核对的 `error_mm` 为 50。第三个场景只尝试过接近，没有拿到回执。

## 谁决定下一步

1. [本地核心](../src/aeros/offline/agent.py)实现 AEROS 的 `Agent` 接口。一个本地规则规划器 `ReactivePlanner` 根据持物与位置观察，每次只提议一个动作。核心持有任务、目标坐标和允许的执行顺序。提前松手或者夹带新坐标的提议会被拒绝。
2. [专业插件](../src/aeros/offline/plugin.py)继承 `ECMBase`。在独立进程里，由可信的无参工厂创建一个实例，安装和激活后执行 `execute(Command) -> bool`。只有明确返回 `True` 才记作收到回执。正常关闭会停用并卸载。可用 `LocalCoreAgent(replay("success"), factory)` 接入另一个可导入的工厂。[测试里的备用插件](../tests/offline/test_agent.py)会逐条检查指令坐标。
3. [独立测量记录](../src/aeros/offline/fixtures.py)在执行前写好，插件不能用自己的回执替代。[到位核对](../src/aeros/offline/arrival.py)逐项检查来源、任务、回执序号、时间、稳定性、持物状态、位置误差和相对旋转。位置允许 10 毫米，角度允许 5 度。第一次核对通过才抓，第三次通过才松。第二、四次核对负责确认抓住和松开。最终还要看到松开之后物体落在目标位置的独立记录。
4. [执行监督](../src/aeros/offline/supervisor.py)对启动就绪最多等 5 秒，每次调用和正常关闭的默认预算分别为 1 秒。驱动出错后结束会话、尝试回收子进程，不再补发指令。最后关闭没有确认，也不能判成功。

## 一次只变一个条件

| 场景 | 尝试 / 回执 | 结果 |
| --- | --- | --- |
| `success` | 4 / 4 | 独立核对物体到位，成功 |
| `grasp-miss` | 1 / 1 | 接近未到位，禁止闭爪 |
| `missing-stop` | 2 / 2 | 抓取后缺稳定证据，禁止搬运 |
| `release-miss`、`release-rotated`、`release-stale`、`holding-lost` | 3 / 3 | 分别因位置、姿态、过期或持物异常拦截松手 |
| `result-failed` | 4 / 4 | 有证据显示物体偏离目标，成功值为 false |
| `result-missing` | 4 / 4 | 缺物体证据，成功值为 null |
| `hang`、`disconnect` | 1 / 0 | 驱动卡死或断连，结果未知，不重试 |

`commands` 记录尝试，`acknowledged` 记录肯定回执，`checks` 记录独立手腕核对。结果未决时，`resource` 仍为 unknown，`task_success` 留空。

## 关掉重开会不会又发一遍

默认每次启动独立使用内存账本。以下两条 Python 命令共用同一份持久账本，在同一终端分别执行。两条预期都返回 1。

```sh
demo_dir=$(mktemp -d)
PYTHONPATH=src python3.11 -S -m aeros.offline disconnect --journal "$demo_dir/attempt.sqlite"
PYTHONPATH=src python3.11 -S -m aeros.offline success --journal "$demo_dir/attempt.sqlite"
```

第二次会得到 `already_attempted`，尝试数为零。进程异常退出时，即使只留下占用记录，下一次仍会被拦住。这个示例只处理一个固定任务，即便成功也不能在同一账本重跑。不同账本对应彼此独立的教学场景。

## 能证明到哪一步

示例使用规则规划、可信假驱动和预先编写的软件记录。无需模型推理、网络服务、物理仿真或硬件。虚拟时钟下，回执间隔 1,000 毫秒，核对发生在回执后 150 毫秒。采样必须严格晚于对应回执，且在核对时不超过 100 毫秒。物体证据还必须晚于松爪记录。物理效果时间 `physical_effect_ms` 留空。

监督器用单调时钟限制驱动调用。启动、调度和回收可能另耗时间。示例假定规划器配合退出、插件可信且不派生子进程。它没有验证真实传感器身份、物理停机、硬实时或完整部署安全性。请勿接入真实执行器。
