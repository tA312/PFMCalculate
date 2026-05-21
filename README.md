# PFMCalculate

![PFM result preview](outputs/table0_preview.png)

## English

PFMCalculate is a small Python toolkit for processing Asylum Research PFM / DART-SSPFM hysteresis loop CSV exports. It was extracted from the active-learning control code so the PFM calculation can be tested and reused offline.

### Features

- Reads both one-line CSV headers from the active-learning exporter and two-line Igor table exports.
- Extracts bias plateau windows and separates on/off hysteresis branches.
- Pairs off-field points with the preceding on-field bias when the off-field bias column is recorded as zero.
- Plots results along the fixed voltage sweep sequence and breaks curves at voltage-direction reversals.
- Calculates raw PFM loop summaries from `Phase`.
- Calculates SHO-derived channels using the same `SolveSHOParms` formula used by Asylum Research Igor code:
  - `Ampd`
  - `Phasd`
  - `QFac`
  - `Freq0`
- Uses Igor-calculated `Ampd/Phasd/QFac/Freq0` columns directly when they already exist.
- Exports processed loop points, scalar features, and a six-panel preview plot with feature summary.

### Repository Layout

```text
pfm_calculate/              Python package
data/raw/                   Example raw loop exports
data/igor_processed/        Example Igor processed on/off curves
outputs/table0_preview.png  Generated preview figure
requirements.txt            Runtime dependencies
```

### Quick Start

```powershell
pip install -r requirements.txt
python -m pfm_calculate.cli data/raw/Table0.csv --out-dir outputs --prefix table0
```

This writes:

- `outputs/table0_points.csv`
- `outputs/table0_features.json`
- `outputs/table0_preview.png`

### Notes

The SHO calculation here is the force-plot / hysteresis-loop path. In Asylum Research v21 this corresponds to the `DART Spectroscopy Panel -> SHO Params` workflow, not the DART image panel `Calc SHO Parms` workflow. Both workflows share the same SHO formula, but they use different input data sources.

## 中文

PFMCalculate 是一个用于处理 Asylum Research PFM / DART-SSPFM 电滞回线 CSV 数据的小型 Python 工具包。代码从主动学习控制程序中拆出，方便在离线环境中测试和复用 PFM 计算逻辑。

### 功能介绍

- 支持主动学习导出的一行表头 CSV，也支持 Igor table 导出的两行表头 CSV。
- 自动识别 bias 平台区间，并拆分 on/off 电滞回线分支。
- 当 off-field 的 bias 记录为 0 时，自动使用前一个 on-field 点的 bias 作为配对电压。
- 可视化时保持固定电压扫描序列，并在电压方向反转处断开曲线。
- 基于 `Phase` 计算普通 PFM 回线特征。
- 使用 Asylum Research Igor 代码中的 `SolveSHOParms` 同一公式计算 SHO 通道：
  - `Ampd`
  - `Phasd`
  - `QFac`
  - `Freq0`
- 如果 CSV 中已经包含 Igor 计算出的 `Ampd/Phasd/QFac/Freq0`，会优先直接使用这些列。
- 输出处理后的回线点、标量特征，以及包含特征摘要的六联图结果预览。

### 目录结构

```text
pfm_calculate/              Python 计算代码
data/raw/                   示例原始回线数据
data/igor_processed/        Igor 软件处理后的 on/off 示例曲线
outputs/table0_preview.png  自动生成的结果预览图
requirements.txt            运行依赖
```

### 快速使用

```powershell
pip install -r requirements.txt
python -m pfm_calculate.cli data/raw/Table0.csv --out-dir outputs --prefix table0
```

运行后会生成：

- `outputs/table0_points.csv`
- `outputs/table0_features.json`
- `outputs/table0_preview.png`

### 说明

这里的 SHO 计算对应的是 force plot / 电滞回线数据路径，也就是 Asylum Research v21 中 `DART Spectroscopy Panel -> SHO Params` 的计算逻辑，不是 DART 图像面板里的 `Calc SHO Parms`。两者共用同一个 SHO 数学公式，但输入数据源不同。

## Result Preview / 结果预览

The preview below is generated from `data/raw/Table0.csv`.

下图由 `data/raw/Table0.csv` 自动计算生成。

![PFM result preview](outputs/table0_preview.png)
