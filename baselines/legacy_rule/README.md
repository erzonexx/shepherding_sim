# Legacy Rule

规则基线复用冻结的羊群动力学、报警和逐帧低层控制。ASI 的 CPU 迁移按 `SwarmEnv` 核对物理帧、移动前终止判据和控制记忆。参考版本和源哈希见 [legacy manifest](../legacy_manifest.json)。

```bash
asi verify-baseline
asi run --config configs/legacy_rule.json --seed 70 --output outputs/example
asi validate-run outputs/example
```

对比时保留场景配置、种子、帧上限和入圈条件。归档保存目标区维护力设置，整场指标记录 `goal_exits` 和 `boundary_violation_frames`。
