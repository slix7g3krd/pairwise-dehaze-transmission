# pairwise-dehaze-transmission

## 领域

游戏、图形与多媒体

## 主题

图像去雾（暗通道先验 DCP 的工程化修复）

## 说明

针对朴素暗通道去雾的六类问题，`imaging/dehaze_transmission.py` 给出对应修复：

| 原问题 | 修复函数 | 做法 |
| --- | --- | --- |
| 全局大气光在大片天空下被高估，近景压暗发灰 | `atmosphere_per_tile` | 4×4 分块，每块取暗通道最亮候选中亮度最高像素，双线性插值 + 高斯平滑成逐像素大气光图，天空块不再劫持全局估计 |
| 白墙等高亮物体被暗通道当成浓雾，纹理抹平 | `transmission_floor` | 透射率限制在 `[t_min, 1]`，导向滤波前后各施加一次，白墙处保留最小透射 |
| 粗透射率方块光晕、树枝周围亮边 | `guided_filter_refine` | 以原图亮度为导向的保边导向滤波（He 等，2010），抹平方块、跟随真实边缘 |
| 雾浓度按距离线性，山谷过曝山顶仍灰 | `height_fog_model` | 以归一化行坐标作海拔代理，`t = exp(-β·d^γ)` 按高度建模厚度，与 DCP 透射率加权融合 |
| 批量固定参数，逆光片整体发蓝 | `adapt_per_scene` | 逐场景检测逆光/顺光/平光（蓝色色偏、天空占比、暗部亮度、雾浓度），自适应去雾强度、下限与灰度世界白平衡增益；`batch_dehaze` 逐图取参 |
| 缺少结果校验 | `compare_result` / `validate_dehaze` / `metrics` / `audit` | 对比度/饱和度/清晰度增益、过曝欠曝、色偏、有限性与形状校验，输出问题清单与严重级别 |

### 主流水线

```
load → adapt_per_scene → estimate → dehaze → export
                          │  分块大气光 → 暗通道粗透射 → 下限
                          │  → 导向滤波 → 下限 → 高度雾融合
                          └→ compare_result / validate_dehaze / audit
任意环节异常 → fallback 保守降级去雾；determinism 校验逐位可复现
```

复原公式 `J = (I - A)/t + A`，并按透射率软混合（高透射天空区信任原像素，
避免除法放大传感器噪声），最后在 YUV 域只对色度做双边滤波压彩噪。
模块内图像统一为 RGB、float64、[0, 1] 的 ndarray。

## 测试

```bash
python -m pytest -q
```

期望全部通过（15 个契约测试）。

## 自检产物

`artifacts/` 下另含合成雾图的分块大气光、各阶段透射率图、去雾前后对比、
逆光/顺光对照、白墙有无下限对照以及 `verification_report.json` 指标报告，
由独立脚本重新生成，不属于测试契约。
