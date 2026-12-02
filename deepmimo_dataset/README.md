# DeepMIMO v3 场景数据导出

从本地静态 DeepMIMO v3 `params.mat` / `BS*_UE_*.mat` 读取全部已有射线路径，调用 DeepMIMOv3 0.2.9 的官方阵列/OFDM 生成器输出 CSI。无需联网下载场景。不会修改场景文件。

## 使用

```bash
conda activate lwm_dmv3_env
cd /home/zhizhen/csiyolo
python deepmimo_dataset/generate.py \
  --scenario city_18_denver --bs 1 2 3 --max-users 256 \
  --output deepmimo_dataset/outputs/city18_example
python deepmimo_dataset/validate.py deepmimo_dataset/outputs/city18_example
```

当前环境已经具备依赖；新环境可 `pip install -r deepmimo_dataset/requirements.txt`。
输出目录必须尚不存在，以免覆盖已有实验。

- `--scenario-root` 默认 `/home/zhizhen/scenarios`。
- `--scenario` 使用实际目录名，例如 `city_18_denver`、`city_17_seattle`。
- `--bs 1 2 3` 指定基站编号；默认只有 1。
- `--max-users 256` 对源文件用户编号均匀抽取，每基站最多 256 个。`0` 表示全部用户。不会只挑选有路径的用户。
- `--chunk-size 128` 控制每个输出分片的用户数。原始 MAT 文件仍由 scipy 整文件读取，超大源文件需要足够内存。
- `--paths-only` 只导出射线参数，不生成大尺寸 CSI。
- 默认 `--bs-shape 64 1 --ue-shape 1 1`，分别表示水平/垂直阵元数。间距半波长、零旋转、全视场、各向同性。
- 默认 `--subcarriers 1024 --selected-subcarriers 64 --bandwidth-hz 102400000`。生成前 64 个子载波，间隔 100 kHz；不是把全部带宽均匀压缩成 64 个子载波。

全量示例（每基站 6970 个位置）：

```bash
python deepmimo_dataset/generate.py --scenario city_18_denver \
  --bs 1 2 3 --max-users 0 --output deepmimo_dataset/outputs/city18_full
```

## 输出与单位

`manifest.json` 保存参数、源文件、DeepMIMO 版本、每分片统计。每个 `.npz` 分片只含数值数组，可用 `np.load(..., allow_pickle=False)` 读取。双极化场景按原文件中的 VV/VH/HH/HV 分别输出；不进行极化间合成。所有路径均保留，不使用官方默认的 5 条路径截断。

| 字段 | 含义 |
|---|---|
| `channel` | complex64，下行 BS→UE，形状 `[用户, UE阵元, BS阵元, 子载波]` |
| `user_id` | 场景内零起始用户编号；联合 scenario、BS、polarization 标识样本 |
| `raw_path_parameters` | 原始 MAT 的完整路径参数，形状 `[用户, 原始参数行, 路径]` |
| `num_paths`, `path_mask` | 每用户路径数及有效路径标记；每分片独立 padding |
| `delay_s` | 绝对到达时延，秒 |
| `excess_delay_first_arrival_s` | 相对本链路最早路径时延 |
| `excess_delay_geometric_s` | 减去 BS–UE 直线距离/c；不保证存在 LOS，也不强制截断负数 |
| `aoa_azimuth_deg`, `aod_azimuth_deg` | 接收/发射方位角，度，保留原始全局坐标约定 |
| `aoa_zenith_deg`, `aod_zenith_deg` | 天顶角，度，从 +z 方向量起，**不是仰角** |
| `aoa_elevation_deg`, `aod_elevation_deg` | 仰角 = 90° − 天顶角 |
| `received_power_dbm` | 射线文件中的接收功率，dBm |
| `power_gain_linear` | 线性功率增益 = 10^((接收dBm − 发射dBm)/10)，无量纲 |
| `amplitude_gain`, `phase_deg`, `phase_rad` | sqrt(功率增益)、原始相位及其弧度值 |
| `complex_gain` | sqrt(功率增益) × exp(j × 相位)，未做 OFDM 归一化 |
| `channel_complex_gain` | 实际 OFDM 路径系数：complex_gain / sqrt(总子载波数)，超时延路径置零 |
| `channel_path_mask` | 有效且未超过 OFDM 时长的路径，时延 < 总子载波数/带宽 |
| `path_los`, `has_los` | 原始每路径 LOS 标记，以及该用户是否存在 LOS |
| `rx_position_m`, `tx_position_m` | UE/BS 三维坐标，米 |
| `distance_m`, `pathloss_db` | 原文件 BS–UE 距离和路径损耗 |

若原始路径具有第 9/10 行，额外导出多普勒速度/加速度；其他未知行仍在 raw 数组保留。当前生成的是静态 CSI，不模拟随时间变化的多普勒相位。city18 没有这些多普勒字段。

填充路径的角度/时延/原始数据为 NaN，增益为零，必须结合 `path_mask` 使用。无路径用户保留，CSI 全零。原始路径数组不会被官方生成器的原地修改污染。若路径超过 OFDM 时长，原始参数依然保留，但不参与 CSI，并记录截断数量。

```python
import numpy as np
from pathlib import Path
file = next(Path('deepmimo_dataset/outputs/city18_smoke').glob('*.npz'))
with np.load(file, allow_pickle=False) as d:
    print(d['channel'].shape)
    candidates = np.flatnonzero(d['num_paths'] > 0)
    if len(candidates):
        i = candidates[0]
        mask = d['path_mask'][i]
        print('delay (ns):', d['delay_s'][i, mask] * 1e9)
        print('complex gain:', d['complex_gain'][i, mask])
```

## 与 CSIYOLO 的关系

这是可用于后续模型适配的原始多径/CSI 数据集，**目前不是原 `EnvDataset` 可直接训练的 `TDATA_*.mat`**。
原工程使用二维、单次散射模型，`P` 是散射点位置，`Para` 是归一化超额时延/角度；还假定首路径是 LOS，并进行特定波束-时延变换与裁剪。
这些场景的原始文件只含端点位置及路径参数，没有反射交互点坐标；多跳路径无法仅凭 AoA/AoD/时延唯一恢复真实散射点，不能虚构 `P` 标签。
此外默认 CSI 为下行，BS 端空间角使用 AoD；若改成上行，需要明确阵列和角度约定。
下一步可以先做时延/角度路径检测任务，修改数据加载、标签与损失/评价，再考虑几何散射点定位。
训练/验证切分应按用户位置或空间区域进行，同一用户在不同基站/极化的样本应一起划分，避免空间相关性造成泄漏。

## 已完成验证

`outputs/city18_smoke`：三个基站各抽取 256 个相同编号的用户位置，共 768 条 BS–UE 链路；92 条有路径，合计 224 条路径，25 条链路有 LOS，最大 10 条路径/链路；没有 OFDM 时延截断。
默认每分片 CSI 为 `[128, 1, 64, 64]`。
`validate.py` 核对每条源射线及用户位置，并独立按阵列导向向量与时延相位重建 CSI。
本次最大归一化误差约 5.82e-8，符合 complex64 精度。详细结果见输出目录 `validation.json`。

参考：
- https://github.com/DeepMIMO/DeepMIMO-python
- https://www.deepmimo.net/docs/resources/specs.html

输出数据位于本目录 `.gitignore` 排除的 `outputs/`；生成与验证脚本可提交 Git。
