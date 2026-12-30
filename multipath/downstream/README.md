# ULA 下游实验

适用于新模式 all-path 二阶或一阶等效径模型，支持 Direct 和 Simplify。运行目录提供 coarse 选择结果和各阶段 best.pt。以下命令在项目根目录执行。

## 准备数据

```bash
cd ~/csiyolo
conda activate lwm_dmv3_env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
# 首次生成六城数据时运行。已有路径文件可直接跳过。
bash multipath/tools/scripts/prepare_downstream_cities.sh
```

脚本独立生成 San Diego、Santa Clara、Fort Worth、Indianapolis、Denver、Oklahoma 六个城市的 BS 1、2、3 路径分片。按场景内 UE ID 随机 70/10/20，seed 42，保留前后向及全部强弱径。空信道不写入，编码时按现有数据视图排除有径超出时延窗的信道。manifest 中的 view_counts 记录排除情况。同一个 UE 跨 BS 共用划分，比例按 UE 数计算。可指定 --split-mode ue-random --split-ratios 0.7 0.1 0.2，旧版按信道随机划分仍可用 random。旧 Denver 版本曾删除纯后向信道。

```bash
RUN=multipath/outputs/train/deepmimov3_true_grid15/ula/cluster_direct_all-path_moment2_nmse_regions_parallel/20261209_202122
DATA=$(ls -d multipath/outputs/data/deepmimov3_city18/paths/20* | sort | tail -1)
# 也可使用以下数据
# DATA=multipath/outputs/data/sionna_munich/paths/20261028_154849
```

## 入口和部署边界

- `tools/downstream_encode.py` 在 UE 侧检测、估计增益并保存反馈。默认生成 train、val、test，也可以指定 `--split train|val|test|all`。
- `tools/downstream_train.py` 只训练 BS 下游头。传 `--run` 时先一次性生成 train、val 反馈，所有 epoch 复用。正常退出和异常栈展开时清理临时反馈。强制杀进程可能留下临时文件。传 `--save-feedback` 改为持久保存所需划分。
- `tools/downstream_infer.py` 默认评测 test，支持 `--split train|val|test`。训练和推理可用 `--feedback-dir` 替代 `--run`，直接加载已有反馈，不加载检测模型。此时 UE 参数以反馈文件为准，更改阈值、观测或增益方法需重新编码。自动分类阈值需要另有 val 反馈。

三个仿真入口均使用 `--data-dir`。训练时提供标签，评价时按 sample_id 关联真值。独立部署时可直接调用 `feedback.read_feedback(folder, split)` 取得 ID 到 Rays 的映射，再调用 `bs/` 下的函数。BS 物理重构示例不需要 UE 检测权重或数据集。

```python
import json
from pathlib import Path
from multipath.data.physics import ChannelConfig
from multipath.downstream.feedback import read_feedback
from multipath.downstream.bs.reconstruction import reconstruct
folder = Path("实际反馈目录")
cfg = ChannelConfig(**json.loads((folder/"manifest.json").read_text())["channel"])
for sample_id, rays in read_feedback(folder, "test").items():
    h = reconstruct(rays, cfg)
```

## 先编码再复用

```bash
python multipath/tools/downstream_encode.py --run "$RUN" --data-dir "$DATA" \
    --observation full --gain-method ls --fine-conf-thres 0.45 --split all
FB=$(ls -d multipath/outputs/downstream/feedback/deepmimov3_city18/ula/full/20* | sort | tail -1)

python multipath/tools/downstream_infer.py --feedback-dir "$FB" --data-dir "$DATA" --task reconstruction
python multipath/tools/downstream_infer.py --feedback-dir "$FB" --data-dir "$DATA" --task losnlos --method first-power
python multipath/tools/downstream_infer.py --feedback-dir "$FB" --data-dir "$DATA" --task localization --method geometry
python multipath/tools/downstream_train.py --feedback-dir "$FB" --data-dir "$DATA" --task localization --method deepsets
```

编码与在线提取共用参数。默认保留全部过阈值路径，不做 Top-K。

|参数|默认值与含义|
|---|---|
|--fine-stage|fine_truth，可选 fine_predicted。均使用预测区域|
|--coarse-conf-thres / --coarse-nms-distance|从 coarse_selection.json 读取，可单独覆盖|
|--fine-conf-thres|0.45|
|--gain-method|ls 默认。network 直接预测，ridge 正则化，weighted-ridge 按置信度倒数加权，refine-ls / refine-ridge 在原生格点坐标上用 L-BFGS-B 变量投影优化位置并重新估计增益|
|--ridge-alpha|0.001，乘观测字典平均列能量。weighted-ridge 再除以置信度加 1e-6|
|--refine-steps / --refine-radius-bins|5 次迭代，每轴相对初始预测最多移动 0.5 个原生格点|
|--observation|独立编码选 full、noisy 或 masked。在线模式根据任务自动选择|
|--snr-db|noisy 观测 SNR，默认 10 dB。按样本和 seed 生成固定噪声|
|--antenna-stride / --subcarrier-stride|masked 默认 4、4。完整行与完整列取并集，观测 43.75%，无额外噪声。缺失位置补零，拟合只看已观测位置|
|--seed / --sample-num|42 / -1，每个划分使用全部样本，正数可用于短测|
|--device / --output-root|默认可用的 cuda:0 或 cpu，输出根默认 multipath/outputs|
|--link-filter|训练及评测可取 all、los、nlos、front-los。仅选择实验子集，几何定位前向版本默认 front-los，已知方向默认 los，其余默认 all|

## 下游任务

同一份 full 反馈可供除估计和插值外的任务复用。每行首个方法是推理默认值。学习方法需指定训练出的 `--checkpoint`。

|--task|--method|条件与输出|
|---|---|---|
|reconstruction|physical|完整观测。反馈实数统计、压缩比、余弦相似度、NMSE|
|estimation|physical、unet|noisy 观测，参考为无噪声 CSI|
|interpolation|physical、unet|masked 观测，另外报告缺失区域 NMSE|
|frequency-extrapolation|physical|高频侧新增 --extra-subcarriers 512，按原频率间隔和归一化外推|
|spatial-extrapolation|physical|阵列正方向新增 --extra-antennas 32，保持原相位参考|
|su-beam|codebook、strongest|--codebook-size 64，码本搜索最大化宽带平均谱效，报告 Top-1/3、波束增益比、速率|
|mu-precoding|rzf、mrt、zf|同场景、BS、极化随机分组，--num-users 4。不足一组的余数单列。--rzf-alpha auto 默认用户数除以线性 SNR|
|losnlos|first-power、delay-spread、deepsets|--los-threshold auto 在验证集最大化 LOS F1。首径功率占比用大于等于，RMS 时延扩展用小于等于，单位 ns。空输出传统法判 NLOS。学习法概率阈值 0.5|
|localization|geometry、deepsets|几何法假设 LOS 并已知所在半空间、同步绝对时延、已知 BS 姿态、固定 UE 高度。--ue-height-m 可指定，默认取场景唯一高度。预测首径定位，空预测和不可行解计入失败。学习法默认预测 BS 局部 XY|
|reflector|geometry-2d、vertical-wall|仅 Sionna 单跳，已知 BS/UE 坐标、同步时延和前向假设。前者要求等高水平传播，后者假设竖直镜面。--los-delay-tol-ns 5 和 --los-direction-tol 0.015625 联合排除直达径。报告一对一位置误差和 0.5/1/2/5 米内 P/R/F1|

外推真值由完整物理径按同一模型生成，假设增益稳定和远场传播。SU/MU 的 --tx-snr-db 默认 10，表示通信基准 SNR。--channel-normalization element 用 CSI 元素 RMS，total 用每子载波阵列总能量的均值开方。预测信道和真实信道独立归一化，MU 每组共享尺度。SU codebook 在预测信道上最大化跨子载波平均谱效，strongest 仍只根据最强径方向选择。Oracle 在真实信道上按相同码本最大化谱效，Top-1/3 也使用此标签。gain_ratio 仍以最大平均功率为分母。MU 每个子载波预编码总功率为 1，参考使用相同预编码方法和真实信道。rate_ratio 均采用平均谱效之比，MU 用组和谱效。旧扫描按样本比值取平均，两版不能直接横比。

### 定位先验和输出

- `--position-target local|global` 默认 local。将全局坐标减去 BS 坐标，再按阵列朝向旋转到 BS 坐标系。输出恢复到全局后计算水平距离。
- `--side-information unknown|known` 默认 unknown。已知版由仿真端从 UE 真实局部 x 符号生成一个额外先验比特，表示 UE 所在半空间，不使用各径方向真值。实际部署需另行提供该比特，未计入路径实数开销。DeepSets 已知版输入该标志，局部目标为 |x|、y，输出时恢复符号。未知版预测有符号 x、y。几何法 unknown 仅在前向 LOS 子集使用正根，known 在全部 LOS 使用对应符号。
- `--use-height-difference` 默认启用，DeepSets 可选 `--no-use-height-difference`，几何法必须已知高度差。独立 DeepSets 推理自动读取 checkpoint 的目标类型、方向先验与高度差开关。历史 checkpoint 按 global 且无附加特征加载。
- metrics.json 的 by_link 按 all、los、nlos、front-los、back-los 汇总进入该次评价的样本。empty 统计空反馈，infeasible 表示非空反馈无几何解。DeepSets 空集合仍可输出位置。均值、中位、RMSE、P90 只统计有解样本，成功率分母包括失败样本。

Munich 含后向路径，未逐径按真值筛除，vertical-wall 表示用该假设处理全部预测，不能视为纯竖直墙面子集。几何误差分位数只统计有解或匹配到的点。

## 学习型任务与在线评测

```bash
python multipath/tools/downstream_train.py --run "$RUN" --data-dir "$DATA" \
    --task estimation --method unet --snr-db 10 --gain-method ridge --epochs 50
TRAIN=$(ls -d multipath/outputs/downstream/train/deepmimov3_city18/ula/estimation/unet/20* | sort | tail -1)
python multipath/tools/downstream_infer.py --run "$RUN" --data-dir "$DATA" \
    --task estimation --method unet --snr-db 10 --gain-method ridge --checkpoint "$TRAIN/best.pt"
# 中断后沿用原总轮数、优化器和调度器状态
python multipath/tools/downstream_train.py --resume-run "$TRAIN"
```

默认 --batch-size 128，--epochs 50，--lr 0.001，--lr-schedule cosine（也可 constant），--weight-decay 0.0001，--train-ratio 1.0。--hidden-width 在 U-Net 默认 16，在 DeepSets 默认 128。每轮按验证损失选择 best.pt。

- 主指标为 final_sf_nmse，插值缺失区另作辅助统计。空反馈跳过 U-Net 训练和验证损失，最终评价仍保留并返回零信道。U-Net 输入仅为反馈参数合成的复数 AD 图，按该图 RMS 归一化，训练使用双通道 MSE。ad_nmse 比较截断图，padded_sf_nmse 比较补零恢复的信道，physical_sf_nmse 比较物理合成信道。final_sf_nmse 只把预测修正量补零逆变换并叠加到物理合成信道，保留窗外响应。均为逐信道线性平均。
- DeepSets 共享逐径 MLP，掩码均值和最大池化，拼接径数、总功率、首径时延和时延扩展特征。分类用 BCE，定位用训练集统计量标准化后的 XY MSE。

## 目录

- `downstream/feedback/场景/ula/观测/时间戳` 中每个 split 一个 NPZ，sample_ids 和 offsets 索引变长集合，params 为秒和方向余弦，gain 为实际尺度 complex64，confidence 为置信度。统计按每径 5 个实数计算，未计 ID 或协议开销。
- `downstream/train/场景/ula/任务/方法/时间戳` 保存 history.jsonl、best.pt 和 last.pt。
- `downstream/test/场景/ula/任务/方法/时间戳` 保存 metrics.json，--save-predictions 可另存 predictions.npz。完整信道与 MU 权重可能占用较多内存和磁盘。
- 所有目录均保存 run_args.json 和 run.log。--save-feedback 长期保留在线生成的反馈。需要所有划分时请单独运行编码入口。

## Denver 单卡扫描

在本机项目根目录激活 lwm_dmv3_env 后运行。脚本首个参数为物理 GPU 编号，默认 0，按本机 CPU 拓扑跳过 CPU 1。默认选用 20261228_144955 全方向 Denver 数据（2771/414/790 条信道）和 20261209_202122 的 Direct + Fine Truth。可传 --run 和 --data-dir 覆盖。

```bash
bash multipath/tools/scripts/sweep_downstream_denver.sh 0
# 中断后指定上次扫描汇总目录，已完成的组跳过，组内未完成的训练从头开始
PILOT=$(ls -d multipath/outputs/downstream/sweeps/deepmimov3_city18/ula/20* | sort | tail -1)
bash multipath/tools/scripts/sweep_downstream_denver.sh 0 --resume-run "$PILOT"
```

固定 Fine 0.45、Coarse 读取预训练最优配置、seed 42。各方法共享数据划分、噪声种子和 MU 分组。支持 --sample-num 24 --epochs 1 做短测。正常运行每个学习模型训练 50 轮，batch 128。扫描只用 ls 和 refine-ridge。单独编码保留全部六种方法。旧扫描只读保留，不与新扫描混合续跑。

|任务|配置|组数|
|---|---|---:|
|CSI、频域外推、空域外推|2 种增益 × 3，外推 512 子载波、32 阵元|6|
|SU、MU|2 种增益 ×（2 种波束选择 + 3 种预编码），64 波束、4 用户，通信基准 SNR 10 dB|10|
|LOS 分类|2 种增益 × 2 种规则，验证集选阈值|4|
|几何定位|2 种增益 ×（前向 LOS、已知方向全部 LOS）|4|
|信道估计、插值|2 种增益 ×（0、10、20 dB 和无噪声 4×4 掩码）|8|
|学习头|2 种增益 ×（估计 10 dB、插值、分类、已知和未知方向的局部定位）|10|

合计 42 组。summary.csv 每组 val、test 各一行，按验证集比较配置。几何和学习定位的样本范围不同。每次只临时保存一种增益和一种观测的反馈，学习头在内存复用特征。每个训练目录的 best.pt 只保存最佳权重及推理所需配置，不保存优化器、last.pt 或逐样本预测。训练轨迹在 run.log 中。独立训练入口仍保存可续训的完整 checkpoint。

- 训练和测试沿用 `downstream/{train,test}/场景/ula/任务/方法/时间戳`，对应关系可查汇总表 train_dir 和 test_dir。
- 每组测试的 metrics.json、val_metrics.json 分别保存测试集和验证集结果，run_args.json 保存增益、阈值等设置。
- `downstream/sweeps/场景/ula/时间戳` 仅存汇总表、目录索引、扫描配置及总日志。续跑时指定这个目录。
