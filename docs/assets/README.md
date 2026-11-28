# 首页视觉资源

| 文件 | 性质与来源 |
| --- | --- |
| `asi-banner.svg` | 原生 SVG 项目横幅；右侧为概念示意，不是实验轨迹 |
| `shepherding-demo.gif` | 从通过 `validate-run` 的真实仿真状态抽帧生成 |
| `shepherding-demo.png` | 同一次回放的最终状态静态图 |

## 演示配置与结果

- 配置：`configs/normal.json`，`legacy_rule` 控制器，seed `70`。
- 一个引导者，20 个正常目标；使用默认目标区保持力。
- 在第 145 帧的运动前检查成功，实际运动 144 次；最终 20 个目标在目标区内。
- 每 3 条状态记录抽取一帧，并包含最后状态；首尾画面额外停留。GIF 的播放速度不代表仿真的真实调度速度。
- 首页呈现的是一个开发案例，不能用于推断成功率、比较方法优劣或宣称机器人部署效果。

## 重新生成

在仓库根目录，安装项目的 `legacy` 扩展依赖后运行：

```bash
asi run --config configs/normal.json --seed 70 --output outputs/readme-demo
asi validate-run outputs/readme-demo
python visualization/render_readme_assets.py --run-dir outputs/readme-demo --output docs/assets
```

使用一个尚不存在的运行目录。生成脚本会先校验完整运行工件，再读取状态；不会修改原仿真数据或重新计算控制策略。依赖 Matplotlib、NumPy 与 Pillow（Pillow 是 Matplotlib 的依赖），运行无需显示服务器。

静态图适用于不播放动画的阅读场景。横幅使用仓库内 SVG，GIF 与 PNG 均可离线读取；README 顶部的版本、Python 与许可标记使用静态 Shields 图片，不表示实时 CI 状态。
