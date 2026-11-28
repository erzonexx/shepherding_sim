<div align="center">

<img src="docs/assets/asi-banner.svg" alt="ASI — Adaptive Shepherding Intelligence" width="100%">

# ASI · 自适应牧羊智能控制系统

**未知动力学与异步决策条件下的鲁棒群体控制研究**

[![Version](https://img.shields.io/badge/Version-0.1.0-2dd4bf?style=flat-square)](pyproject.toml)
[![Python](https://img.shields.io/badge/Python-%E2%89%A5%203.10-38bdf8?style=flat-square)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-a78bfa?style=flat-square)](LICENSE)
[![Stage](https://img.shields.io/badge/Stage-Research%20Foundation-fb923c?style=flat-square)](docs/asi/RESEARCH_ROADMAP.md)

[快速开始](#快速开始) · [系统架构](#系统架构) · [当前能力](#当前能力) · [研究路线](#研究路线) · [文档导航](#文档导航)

</div>

---

## 让每一次控制决策都可以复现和检验

**Adaptive Shepherding Intelligence（ASI）** 面向一个持续迭代的研究流程：生成群体控制场景，记录完整轨迹，比较候选策略，检验失败原因，再将通过独立评估的改进接回系统。

当前 **v0.1** 已建立 CPU 仿真、规则控制、专属数据格式、配对基准和离线延迟审计。原始 [shepherding_sim](https://github.com/erzonexx/shepherding_sim) 的实现与研究记录完整保留；新入口位于 `src/shepherding`。后续在线辨识、学习型世界模型和 Qwen 将按阶段接入，LLM 作为可替换的候选决策组件。

<p align="center">
  <img src="docs/assets/shepherding-demo.gif" alt="真实规则控制轨迹：一个引导者将 20 个目标引导至目标区" width="100%">
</p>

<p align="center">
  <sub>真实仿真回放 · normal / seed 70 / legacy_rule · 第 145 帧检查成功，实际运动 144 次</sub><br>
  <sub>抽帧播放，播放速度仅用于展示；这是一个开发案例，不代表统计性能结论。</sub><br>
  <a href="docs/assets/shepherding-demo.png">查看静态图</a> · <a href="docs/assets/README.md">数据来源与重新生成</a>
</p>

### 工程验收快照

| 完整测试 | 子测试 | 原版冻结文件 |
| :---: | :---: | :---: |
| **404 项通过** | **133 项通过** | **126 个 SHA-256 一致** |

验收于 **2026-11-27**，环境为 Linux x86-64 / Python 3.12.14 / CPU。这是已记录的工程验收快照；原版 344 项测试包含在完整测试中。详细范围与限制见[验收记录](docs/asi/VALIDATION.md)。

## 快速开始

在仓库根目录使用 **Python ≥ 3.10**。基础仿真只需要 CPU。

### 1 · 安装

<details open>
<summary><b>Linux / DGX Spark</b></summary>

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,legacy]"
asi verify-baseline
```

</details>

<details>
<summary><b>Windows PowerShell</b></summary>

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,legacy]"
asi verify-baseline
```

</details>

仅使用新 CPU 入口可安装 `python -m pip install -e .`；完整测试和旧图形、Parquet、API 工具需要上面的扩展依赖。`asi` 可以替换为 `python -m shepherding`。基线校验及旧实验脚本需要保留整个源码 checkout。机器分工见[部署说明](deployment/README.md)；上述验收尚未覆盖用户的 Xeon/Windows 或 Spark/ARM。

### 2 · 运行并验证

```bash
asi run --config configs/normal.json --seed 70 --output outputs/normal-70
asi validate-run outputs/normal-70
```

每次运行生成一套可审计的工件，输出目录拒绝覆盖：

| 文件 | 用途 |
| --- | --- |
| `manifest.json` | 场景、配置、版本来源与文件校验信息 |
| `states.jsonl` | 完整精度的决策前状态与最后状态 |
| `actions.jsonl` | 逐帧执行动作 |
| `truth.json` | 独立保存的真实类型和有效物理设置 |
| `metrics.json` | 成功检查、完成帧数、离圈、边界违规与移动路程 |

`validate-run` 会根据轨迹复算核心指标。控制器的观测接口不包含真实类型标签；已知模型的反事实预测具有明确标记的特权信息访问。

<details>
<summary><b>运行完整测试</b></summary>

```bash
python -m pytest -q
```

若宿主第三方 pytest 插件影响隔离，可参考[验收记录](docs/asi/VALIDATION.md)中的命令。已记录的测试通过说明迁移和工具行为，正式历史实验的统计复现仍需单独进行。

</details>

## 系统架构

**已实现的在线规则闭环与离线介入审计，共用可追踪的数据与评估协议。** 实线表示当前路径，虚线表示后续接入；未来组件以浅紫色标识。

```mermaid
flowchart TD
    subgraph Runtime["在线运行 · 已实现"]
        Sim["仿真与动力学"] --> Obs["观测与异常检测"]
        Obs --> Rule["规则控制器"]
        Rule --> Act["低层执行"]
        Act --> Sim
    end

    subgraph Audit["离线审计 · 已实现"]
        Candidates["规则与数值候选"] --> Forecast["已知模型反事实预测"]
        Forecast --> Gate["有限延迟准入与规则对照"]
    end

    Obs --> Candidates
    Sim -->|特权真值与完整记忆| Forecast
    Gate -.-> Act
    Obs -.-> Identify["在线行为辨识"]
    Identify -.-> Candidates
    Identify -.-> Learn["学习模型反事实预测"]
    Learn -.-> Gate
    Qwen["可选 Qwen 候选组件"] -.-> Candidates
    Sim --> Dataset["Shepherding Dataset"]
    Act --> Dataset
    Dataset --> Bench["ShepherdingBench"]
    Bench -.-> Learn

    classDef implemented fill:#e6f7f4,stroke:#0f766e,color:#134e4a
    classDef future fill:#f2edff,stroke:#8b5cf6,color:#4c1d95,stroke-dasharray:5 4
    classDef evidence fill:#eaf3fc,stroke:#3579ab,color:#143d5c
    class Sim,Obs,Rule,Act,Candidates,Forecast,Gate implemented
    class Identify,Learn,Qwen future
    class Dataset,Bench evidence
```

当前在线执行策略为 **`legacy_rule`** 与 **`rule_no_repair`**。候选预测和延迟准入通过独立离线实验使用，尚未接成完整鲁棒自适应闭环。接口、状态与信息边界见[架构说明](docs/asi/ARCHITECTURE.md)。

## 当前能力

| 模块 | v0.1 状态 | 当前范围 |
| --- | :---: | --- |
| Simulation Engine | **可运行** | 与原 `SwarmEnv` 逐帧对照；每回合独立配置、RNG 与控制记忆 |
| Observation & Detection | **可运行** | 位置、速度、报警接口；控制器不接收真实类型标签 |
| Candidate Generation | **可运行** | 相关修复模式各至多 3 个目标，始终保留 `FOLLOW_RULE` |
| World Model Reference | **离线工具** | 使用已知动力学与真实类型；一次介入后交还规则 |
| Robust Intervention | **离线工具** | 到达时效、报警、资格、导航点及有限延迟集合中的最小收益检查 |
| Shepherding Dataset v1 | **可运行** | 完整精度 JSONL、真值分离、来源与校验、场景族分割协议 |
| ShepherdingBench v1 | **可运行** | 批量运行与配对比较；拒绝缺失、重复或协议不一致的配对 |
| 在线辨识 / GNN / GRU | **规划中** | 已定义模块边界与阶段验收条件 |
| Qwen 推理 / 微调 | **规划中** | 保留历史实验；新接口尚未连接模型服务 |
| 在线鲁棒闭环 / 机器人部署 | **规划中** | 需要独立控制收益、实时性与部署验证 |

### 两个可立即运行的研究入口

<details>
<summary><b>① 配对基准：规则修复究竟带来什么变化？</b></summary>

```bash
asi benchmark --config configs/mixed_abc.json --seeds 70,71 --controller legacy_rule --output outputs/rule-batch
asi benchmark --config configs/mixed_abc.json --seeds 70,71 --controller rule_no_repair --output outputs/no-repair-batch
asi compare outputs/rule-batch outputs/no-repair-batch
```

以同一场景为单位，比较成功率差、配对恢复/损失数量、截断完成帧数差和双侧精确 McNemar p 值。配对同时核对初始状态、逐羊类型和有效物理设置。

两个开发种子用于工具检查，没有统计功效保证；多重比较未自动校正。正式研究需要预先登记主要对比、独立测试集和统计方案。详见 [ShepherdingBench](benchmarks/README.md)。

</details>

<details>
<summary><b>② 延迟审计：一个介入决定到达时是否仍然有效？</b></summary>

```bash
asi delay-study --config configs/mixed_abc.json --seed 70073 --trigger-frame 750 --delays 0,1,3 --horizon 400 --output outputs/delay-study.json
```

在触发时生成固定候选并保留原始报警，复制仿真、检测器和规则记忆，按规则推进到每个到达时刻，然后比较继续规则与一次介入。各到达时刻共享评价截止帧，窗口内未完成记为删失。

准入要求候选在指定延迟集合中均有效，且最小配对收益严格大于 `--margin`。默认快照有效期为 5 帧，可通过 `--max-age-frames` 调整。

该已研究场景的验收结果为 **7 个候选（含规则）、17 个合法候选预测、0 个准入通过**，仅说明工具能够执行并给出拒绝结果。有限集合的已知模型预测不构成闭环安全或全局稳定性证明；本版尚未模拟真实网络延迟和在线模型不确定性。

触发前已终止时命令会明确报错；没有相关报警时，候选集只含规则参照。详见[验收记录](docs/asi/VALIDATION.md)。

</details>

## 研究路线

总主题：**Robust and Adaptive Shepherding Control under Unknown Dynamics and Asynchronous Decision-Making**。

| 阶段 | 核心问题 | 进入下一阶段所需的证据 |
| --- | --- | --- |
| **Phase 0** · 复现 | 迁移是否保持原控制行为和实验语义？ | 工程对照通过；正式旧结果另行复现 |
| **Phase 1** · 延迟与可恢复性 | 介入收益何时因延迟而反转？ | 独立验证延迟机制、补偿收益与计算代价 |
| **Phase 2** · 在线辨识 | 未知异质行为能否被有效识别并用于控制？ | 真值与名义模型存在可测差距，简单辨识具有合适参照 |
| **Phase 3** · 学习模型 | 学习世界模型是否改善闭环控制？ | 相比简单辨识获得实际控制收益 |
| **Phase 4** · Qwen | 同信息、同权限、同预算时，LLM 何时有额外价值？ | 相比强基线存在额外价值，选择性调用值得其成本 |
| **贯穿项目** · 持续迭代 | 新模型如何可靠地替换旧版本？ | 场景族分割、独立回归、版本记录与回退机制 |

每阶段设验收与停止条件，详见[研究路线图](docs/asi/RESEARCH_ROADMAP.md)。

| 计算资源 | 主要职责 |
| --- | --- |
| **Xeon · 128 GB** | 数值仿真、参数扫描、候选搜索、数据生成与独立统计评估 |
| **DGX Spark · 128 GB** | 后续 GNN / GRU / 世界模型训练，以及 Qwen 推理与适配实验 |

当前工具链可以仅用 CPU 运行。硬件任务划分是后续规划，尚无这两台机器的实测吞吐或训练结果。历史正式实验使用过 `Qwen3.6-35B-A3B`；`configs/models/qwen3.8-27b.example.json` 只是未来组件的元数据示例，不代表模型已接入或完成训练。

## 文档导航

| 想了解什么 | 从这里开始 |
| --- | --- |
| 系统层次、数据流与接口 | [项目架构](docs/asi/ARCHITECTURE.md) |
| 科学问题、阶段门槛与停止条件 | [研究路线图](docs/asi/RESEARCH_ROADMAP.md) |
| 原版如何冻结、迁移和复现 | [迁移说明](docs/asi/MIGRATION.md) |
| 已经验证了什么 | [分支验收记录](docs/asi/VALIDATION.md) |
| 专属数据集格式与分割规则 | [Shepherding Dataset](datasets/README.md) |
| 场景配对、指标与比较协议 | [ShepherdingBench](benchmarks/README.md) |
| 两台机器如何分工 | [部署说明](deployment/README.md) |
| 轨迹图与项目演示 | [可视化约定](visualization/README.md) · [首页资源说明](docs/assets/README.md) |
| 历史实现与实验记录 | [原 README](docs/legacy/README.md) · [实验记录](EXPERIMENT_NOTES.md) · [Spark 记录](SPARK_SETUP.md) |

<details>
<summary><b>查看仓库目录职责</b></summary>

| 路径 | 职责 |
| --- | --- |
| `src/shepherding/simulation`, `dynamics`, `observation`, `detection` | 仿真隔离、动力学桥接、观测与报警 |
| `src/shepherding/controllers`, `intervention`, `world_model` | 执行与候选接口、离线准入、已知模型参照 |
| `src/shepherding/identification`, `llm` | 后续辨识与可选模型接口 |
| `src/shepherding/evaluation` | 数据校验、版本来源与配对评估 |
| `baselines`, `configs` | 原版哈希清单、基线入口与可运行配置 |
| `datasets`, `benchmarks` | 数据协议、场景分割和开发基准 |
| `experiments` | 原实验与新研究方向的独立入口 / 协议 |
| `models`, `deployment`, `visualization` | 模型版本、部署和科研可视化 |
| `docs/asi`, `docs/legacy` | 新架构文档与原说明归档 |

适配器继续调用原动力学和控制器；旧模块尚未全部物理迁入新包。

</details>

<details>
<summary><b>查看保留的实验语义与解释边界</b></summary>

- 一个引导者、默认 20 个目标。`configs/legacy_rule.json` 对应原默认 3A / 3B；`configs/mixed_abc.json` 对应 5A / 5B / 5C / 5Normal。
- 每帧先检测报警，再在**运动前**判断全员是否严格满足 `distance < GOAL_RADIUS`。成功帧不再移动或产生控制动作。
- 正常场景 seed 70 在预算 144 帧时，最后运动后已全员入圈仍按旧协议记超时；预算 145 帧时才检测成功。该边界有独立对照测试。
- 速度单位是空间单位 / 帧；名义 `nominal_hz=10` 用于记录和展示，不改变动力学，也不代表真实 10 Hz 调度。
- 目标区保持力是可关闭的仿真假设。首次全员入圈与持续保持是不同任务；v1 保留首次入圈任务，另记录离圈和边界违规。
- 初始种子与完整轨迹前缀可用于重建记忆；任意中间帧的持久化恢复检查点属于后续扩展。
- 数据校验检查格式、来源、测量和协议一致性；独立物理重放与正式性能评估是额外验证步骤。

</details>

## 来源与许可

ASI 从 [erzonexx/shepherding_sim](https://github.com/erzonexx/shepherding_sim) 逐步迁移。原代码、测试、实验记录与作者信息保留，遵循 [MIT License](LICENSE)。

`baselines/legacy_manifest.json` 记录冻结来源 `799a7ccd55303b10a0923867102aae04dbe37aef`；运行 `asi verify-baseline` 可检查原文件是否改变。根 README 与忽略规则属于新增说明，不在冻结范围内。

<div align="center">
  <sub>可复现的仿真 · 可审计的决策 · 有证据的迭代</sub>
</div>
