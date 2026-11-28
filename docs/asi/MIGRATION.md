# ASI 迁移与复现

## 历史参照

冻结参照为 `799a7ccd55303b10a0923867102aae04dbe37aef`。根目录的历史控制与仿真模块、`experiments/` 既有实验脚本及研究记录继续供历史复现。迁移使用独立的 `src/shepherding` 包与 `asi` CLI。源哈希登记在 [legacy manifest](../../baselines/legacy_manifest.json)。历史实验的时钟、控制权限与模型配置以其对应的[研究记录](../../EXPERIMENT_NOTES.md)为准。

## CPU 快速复现

在源码检出根目录使用 Python 3.10 或更新版本运行。命令默认使用本地 CPU，无模型端点依赖。也可使用 `python -m shepherding` 作为 `asi` 的入口。

```bash
python -m pip install -e '.[dev,legacy]'
asi verify-baseline
python -m pytest -q
asi run --config configs/legacy_rule.json --seed 70 --output outputs/example
asi validate-run outputs/example
asi benchmark --config configs/mixed_abc.json --seeds 70,71 --output outputs/benchmark
asi delay-study --config configs/mixed_abc.json --seed 70 --trigger-frame 180 --delays 0,1,3 --horizon 60 --output outputs/delay-study.json
```

配对比较对已生成的两组结果运行以下命令。两组使用相同场景协议与种子集合，目录中的每个场景只出现一次。

```bash
asi compare outputs/arm_a outputs/arm_b
```

## 迁移核对表

- [ ] 安装后核对冻结源码哈希，运行历史和 ASI 测试。
- [ ] 用相同配置和种子核对位置、速度、规则模式、报警及终止帧。覆盖正常和异质场景、初始终止、帧上限，以及多个实例交错运行。
- [ ] 核对移动前的严格半径首次全群入圈判据和目标区维护力设置。整场汇总使用 `goal_exits` 和 `boundary_violation_frames`，延迟预测可查看 `minimum_boundary_margin`。离散帧和名义显示频率分别记录。
- [ ] 核对常规观测与特权真值的工件边界。将 policy、延迟变体及同一初始场景的其他衍生轨迹分到同一数据集分区。
- [ ] 校验 v1 工件的版本、种子、场景配置、代码与运行时来源、全精度轨迹和执行动作。复现时从初始种子和配置重跑完整前缀以重建控制器与探测器记忆，并使用新输出路径。任意帧检查点为后续格式。
- [ ] 对比延迟条件时保持触发快照与协议相同，分别核对零延迟、到达时失效与窗口删失。结论限定于候选集合、已知模型、预测窗和一次介入。

## 实现状态

可运行范围包括 CPU 规则仿真、无类型标签观测、有限候选枚举、特权已知模型预测、严格鲁棒准入工具、离线延迟实验、版本化运行工件和配对评估。在线行为辨识、学习世界模型、Qwen 适配与训练、完整的鲁棒自适应闭环按[研究路线图](RESEARCH_ROADMAP.md)推进。
