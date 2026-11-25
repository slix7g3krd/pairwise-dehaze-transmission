# pairwise-dehaze-transmission

## 领域

游戏、图形与多媒体

## 主题

图像去雾

## 说明

分块大气光、透射率下限与导向滤波。

初始状态下 `imaging/dehaze_transmission.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
