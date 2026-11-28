# 配对基准

基准以场景为单位。两组必须匹配场景协议和种子集合，每组的场景记录唯一。验证运行工件后比较成功率、救回与退步、封顶完成帧数；任务失败使用其配置的帧上限计入。报告成功样本的完成帧数时注明分母。

```bash
asi benchmark --config configs/mixed_abc.json --seeds 70,71 --output outputs/benchmark
asi compare outputs/arm_a outputs/arm_b
```

比较命令读取两组已经生成且相互匹配的结果。登记场景族、种子、初始世界及衍生场景来源。固定窗反事实使用删失口径单独分析。完整协议见[迁移指南](../docs/asi/MIGRATION.md)。
