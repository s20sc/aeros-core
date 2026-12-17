<p align="center">
  <img src="docs/assets/hero.png" alt="AEROS — 面向 LLM 驱动机器人的运行时治理层" width="720">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL-3.0 + Apache-2.0" src="https://img.shields.io/badge/license-AGPL--3.0%20%2B%20Apache--2.0-0066ff"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-00c2a8">
  <a href="https://aerosbot.com/research"><img alt="Research papers" src="https://img.shields.io/badge/papers-arXiv-0066ff"></a>
  <a href="https://aerosbot.com"><img alt="Website" src="https://img.shields.io/badge/web-aerosbot.com-00c2a8"></a>
  <img alt="Tests" src="https://img.shields.io/badge/tests-2483-0066ff">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

# AEROS

**面向 LLM 驱动机器人的运行时治理层。** LLM 负责提议，AEROS 决定什么动作可以真正落到物理世界。

> *任何 planner，任何 backend，治理就活在两者之间。*

**官网：** [aerosbot.com](https://aerosbot.com)

AEROS 坐在 LLM agent 与实体机器人之间。LLM 提议的每一个动作，在驱动执行器之前，都要依次经过准入（能力检查）、策略（环境作用域规则）、契约（版本化的 ECM 兼容性）、运行时安全（力 / 速度 / 工作空间边界）和人工接管（5 种权限模式）。每一次裁决都落进一条结构化、以 cause-id 串联的审计链——而 agent 的身份，在能力升级、backend 更换、跨部署迁移之后，仍然逐字节稳定。

像 NVIDIA OpenShell 这类 sandbox 运行时，隔离的是一个 agent 进程能碰到的东西——文件系统、网络、进程、推理。AEROS 治理的是那一层运行时看不见的东西：正在行动的是哪一个**具身个体**、在谁的授权之下、落在什么样的行为边界里、留下什么可审计的历史。**OpenShell 治理基础设施，AEROS 治理个体。** 两者可以叠加。

**[用一个本地核心和专业插件完成取放](docs/OFFLINE-PICK-PLACE.zh-CN.md)**

手腕还差 5 厘米就要松手，谁能拦住它？在仓库根目录用 Python 3.11 及以上版本运行两个场景。支持 macOS 和 Linux，仅用规则规划和假驱动。

```sh
PYTHONPATH=src python3.11 -S -m aeros.offline success
PYTHONPATH=src python3.11 -S -m aeros.offline release-miss
```

第二条命令会按预期返回 1。读最后一次手腕核对就能看到原因。

---

## 架构一览

<p align="center">
  <img src="docs/assets/architecture.png" alt="AEROS 架构：LLM planner → StructuredIntent → AEROS 治理运行时（准入、策略、契约、运行时安全、接管；ECM 协议、持久 agent、记忆、进化、fleet、marketplace、审计链）→ 感知、导航、VLA 回路 → 机器人 backend" width="640">
</p>

英文版 README 附有等价的 ASCII 文本版架构图（可展开查看完整细节）。

## 仓库里有什么

| 能力 | 状态 |
|---|---|
| 治理闸（准入 / 策略 / 契约 / 运行时安全 / 接管） | **已在仓库** |
| ECM 能力协议（版本化包、Ed25519 签名、进程 sandbox + seccomp） | **已在仓库** |
| 审计链（哈希串联、签名、cause-id 溯源） | **已在仓库** |
| 持久 agent（冻结的 `PersonaCore`、自适应叠加层、`identity_hash` 不变量） | **已在仓库** |
| 情景记忆 + 语义固化 + active dreaming | **已在仓库** |
| 能力进化（validator → shadow → canary 流水线，受治理的回滚） | **已在仓库** |
| 跨部署迁移（签名迁移包、身份逐字节相等） | **已在仓库** |
| Fleet 协同（registry、trust、delegation、recovery） | **已在仓库** |
| 能力 marketplace（registry server、认证、计费 hook） | **已在仓库** |
| Provider SDK + JSON schema（`StructuredIntent` 边界协议） | **已在仓库**，Apache-2.0 |
| MCP server（任何支持 MCP 的 LLM 都能驱动一台受治理的机器人） | **已在仓库**，Apache-2.0 |
| OpenClaw 插件（TypeScript） | **已在仓库**，Apache-2.0 |
| FastAPI bridge + MuJoCo 仿真 backend（Franka、Unitree Go2、Unitree G1） | **已在仓库** |
| ROS 2 / 真机适配器（运动控制已可用；夹爪反馈仍为开环——当作硬件 bring-up 脚手架看待） | **已在仓库** |
| 感知（RGB-D 检测，SHA-256 锁定的惰性权重）+ 导航（costmap + A*），经 bridge ECM 执行器端到端打通 | **已在仓库** |
| 受治理的 VLA 回路（sidecar 隔离推理；确定性 stub + SmolVLA backend） | **已在仓库** |
| 可复现基准套件 + leaderboard | roadmap |
| 受治理的 CaP-Agent0 集成（AEROS 治理下的 code-as-policy agent） | roadmap，进行中 |

## 快速开始

```bash
git clone https://github.com/s20sc/aeros-core.git
cd aeros-core
make setup              # venv + runtime/dev/bridge/mcp 依赖
make test-fast          # 冒烟跑一遍测试
make bridge-foreground  # 受治理的 FastAPI bridge，在当前终端前台运行
```

完整走查见 [`docs/QUICKSTART.md`](docs/QUICKSTART.md)；代码组织所围绕的七条核心信念见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)；上手写你的第一个受治理能力模块见 [`docs/ECM_GUIDE.md`](docs/ECM_GUIDE.md)。

在一台干净机器上（CI、协作者的笔记本、演示 VM）：

```bash
cd docker
docker compose --profile bridge     up --build   # 仅 bridge，mock 机器人
docker compose --profile bridge-sim up --build   # bridge + MuJoCo 仿真
```

## 这一版还没放出来的

出于成熟度而非许可考虑暂时留在后面——每一项都会在达到仓库内模块已经跨过的那条线之后放出：

* **生成式 API 参考文档。** 之前手写的参考描述的是一套已被取代的同步机器人接口；从当前 `aeros.interfaces` 生成的准确参考，会随文档站改版一起发布。
* **基准套件 + leaderboard。** 治理基准（scenario YAML、矩阵 runner、评分）正在为跨运行时可比性重做，稳定后再公开。
* **叙事式 demo。** 面向投资人 / 走查的 demo 驱动依赖上面那套基准 harness，随其之后发布。
* **受治理的 CaP-Agent0**——在 AEROS 治理下运行一个 code-as-policy agent，能力持平、治理开关可测量——在 roadmap 上进行中。

已发布模块背后的研究——保持身份的进化、联邦式单 agent 机器人、持久情景记忆、受治理的个体化——以一系列 AEROS 论文发表；见 [引用](#引用)。

## 许可

AEROS 采用双许可：

* **AGPL-3.0-or-later** 覆盖整个仓库（[LICENSE](LICENSE)）——可自由使用、研究、修改；如果你把修改后的 AEROS 作为网络服务运行，请一并分享你的改动。
* **Apache-2.0** 覆盖第三方必须依赖构建的集成表面：[`src/aeros/interfaces.py`](src/aeros/interfaces.py)、[`src/aeros/providers/`](src/aeros/providers/)、[`src/aeros/mcp/`](src/aeros/mcp/)、[`bridge/schemas/`](bridge/schemas/)、[`ecm_library/`](ecm_library/) 和 [`openclaw-plugin/`](openclaw-plugin/)（各自带 LICENSE）。写一个 planner 适配器、一个 ECM、或一个 MCP 集成，都不会牵连你自己的代码。

**提供商业许可** ——面向无法采用 AGPL 的部署，请联系维护者。外部贡献需要签署 CLA（以保持双许可的可能）；该流程随第一个被接受的 PR 落地。

## 商标

AEROS 名称、logo 及相关身份资产，不授予不受限的商业品牌使用。Fork 与衍生作品不得暗示与原 AEROS 项目的官方从属关系。见 [TRADEMARK.md](TRADEMARK.md)。

## 引用

如果你在研究中用到 AEROS，请引用相关的 AEROS 论文——论文是理论基础，本仓库是工程实现。仓库本身的引用信息见 [`CITATION.cff`](CITATION.cff)。
