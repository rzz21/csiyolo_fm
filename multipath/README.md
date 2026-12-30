# 多径结构化检测：DeepMIMO / Sionna

本项目从射线参数合成 CSI，研究等效簇检测和簇内多径细分。检测网络输出路径参数，下游模块可进一步估计 UE 坐标和单跳反射点。

## 推理可用信息与评价边界

正式级联推理只允许使用当前信道的完整复数观测 CSI、已知阵列和 OFDM 配置、训练好的权重及验证集选定的参数。estimated 额外假设已知当前输入中是否存在 LOS。不得用真实径数、位置、增益、簇成员、真实区域或无噪声参考信道指导逐样本预测。

| 路线 | 推理时如何处理 LOS |
|---|---|
| all-path | 直接检测全部目标径，无需 LOS 标记 |
| nlos / estimated | 仿真从输入路径标记取得 LOS 存在性。无 LOS 时直接检测，有 LOS 时网络从完整观测估计位置，单径 LS 拟合复增益并减去估计响应。缓存保存同一估计过程的结果。未知存在性时还需分类或拒检机制 |
| nlos / oracle | 使用真实 LOS 响应，仅作对照。推理默认可能继承训练设置，使用 oracle 训练的权重做实际评价时请显式传入 `--los-source estimated --los-checkpoint 路径` |

正式级联使用 `--region-source predicted`，仅根据 coarse 预测裁剪 fine 区域。即使加载 `fine_truth/best.pt` 也可以这样评价。`--region-source truth` 和 fine_truth 训练时的真值区域验证只用于诊断。simplify 路线推理使用网络生成的简化图。开启 `--fit-complex-gain` 后，最终级联在消除前的完整观测上固定预测位置联合拟合所有复增益，包括重新估计 LOS 幅度和相位。拟合结果不反馈重跑检测。

当前入口是仿真评测程序，仍读取射线文件合成观测、筛选样本、生成标签和计算指标。前向筛选、输入功率筛选、按真值判断超窗或可分性属于离线数据设定，不能假设实测 CSI 可按真实路径执行这些操作。旧模式 15 场景扫描保留全部输入径，20 dB 用于目标和目标超窗筛选。结果只代表筛选后样本。

**观测归一化** 输入与标签共用加噪后、消除 LOS 前的完整观测 CSI 的 RMS。仿真用干净信道功率设定噪声方差，重建评价仍以干净信道为参考。无噪声结果不变。历史加噪权重训练时使用干净信道 RMS，复现实验需注意尺度差异。estimated 加噪时使用 CPU 输入生成（`--input-device cpu`），逐次估计 LOS，不复用无噪声 LOS 表。

### UE 与 BS 分开部署

[下游任务使用说明、参数和命令](downstream/README.md) · 学习型下游任务默认先生成一次反馈，再训练 BS 网络。

- **UE** 仅使用任务允许的观测检测路径和估计复增益。去噪用带噪 CSI，插值只用已采样位置拟合，外推只用已观测频带或阵元。缺失位置的补零值不参与拟合。归一化尺度由可用观测确定。
- **反馈** 包含通过阈值筛选的全部路径，每径发送时延、方向余弦、复增益实部和虚部、置信度。UE 在反馈前恢复增益尺度。若发送归一化增益，须另传恢复尺度并计入开销。
- **BS** 只接收反馈参数，结合已知阵列、OFDM 配置及任务声明的先验做决策。可用参数合成 CSI。原始观测、UE 中间特征和参考 CSI 均不作为 BS 输入。下游 U-Net 只处理由反馈合成的角时延响应。
- **复增益估计与任务独立选择**。各任务均可比较网络直接输出、联合 LS、Ridge、置信度加权 Ridge，以及先局部细化路径位置再拟合增益。位置细化后反馈更新的位置和增益。新增下游入口支持这六种方法，原级联入口保持原有行为。
- **评价** 由仿真端持有真值。LOS 分类不传入 LOS 标记。已知 LOS 子集的几何定位与先分类再定位分开报告，定位成功率包含空预测和无可行解的样本。

## 阅读顺序

1. 数据生成与物理约定。
2. 方法路线与 LOS 处理。
3. 训练、验证选参和测试入口。
4. 参数参考与输出文件。


## 跨服务器路径配置

环境变量 `CSIYOLO_BASE_DIR` 默认为 `/home/zhizhen`。仓库内路径原本就按`__file__`或shell脚本位置定位；新机器只需保留目录结构并设置：

```bash
export CSIYOLO_BASE_DIR=/data5/renzhizhen
cd "$CSIYOLO_BASE_DIR/csiyolo"
# 使用该服务器已安装的Python环境；无需修改系统HOME变量。
```

默认场景目录变为`$CSIYOLO_BASE_DIR/scenarios`，输出仍在当前仓库的`multipath/outputs`。可选覆盖：`CSIYOLO_SCENARIO_ROOT`、`CSIYOLO_OUTPUT_ROOT`（通用训练/准备入口输出根）、`CSIYOLO_TEMP_ROOT`（默认仍/tmp/multipath_pretrain）。显式命令行目录优先于默认值。历史批处理脚本中相对仓库的outputs路径保持原布局，不要只改输出根却不迁移其依赖数据。

路径函数集中在`multipath/paths.py`。主要训练/推理/恢复入口读取旧JSON/checkpoint配置时，将`/home/zhizhen/…`映射到新BASE_DIR；仅在内存中映射，不批量改写历史文件。设置TEMP_ROOT时也映射旧/tmp/multipath_pretrain前缀。运行时仍需实际复制所需数据和权重，环境变量不会下载/搬运文件；随意自定义的其他绝对前缀需显式参数覆盖。旧的结果文档内绝对链接、第三方论文代码配置及一次性历史绘图/汇总脚本不自动全盘重写。

路径接入文件：`common.py`、`data/dataset.py`、`inference/los.py`、`resume.py`/`resume_legacy.py`、`clusters/engine.py`/`engine_fast.py`；tools中的`prepare.py`、`prepare_sionna.py`、`pretrain.py`/`pretrain_legacy.py`、`train.py`、`infer.py`、`train_fine_selected.py`、`benchmark_fine.py`，以及`deepmimo_dataset/generate.py`。新增测试为`tests/test_paths.py`；标签方法新增测试为`tests/test_power_weighted.py`。

## 三径 / 六径矩匹配等效模式

通过 `--cluster-mode --cluster-target moment-equivalent` 开启；默认 `--cluster-target true-paths` 保持旧模式。新模式目前仅支持 **ULA二维时延–空间坐标**，不将三维UPA强行套入三/六矩模型。训练与推理仍从`tools/train.py`、`tools/infer.py`进入；15场景统一调度使用`tools/pretrain.py`。

### 数据、标签与网络路线

新模式保留全部已存储有效路径：`path-sector=all`、输入和目标功率阈值均为`none`、`delay-window-policy=input`。任一路径超出时延输入窗就排除整个信道，弱径也计入；不删除后向径。显式传入冲突的数据选项会报错。新的多场景生成在划分前筛选；读取已有数据时保留原split，仅过滤不合格信道，不重新划分。训练输出`data_view_counts.json`记录视图筛选数量，多场景输出另有`data/data_summary.json`记录源数据筛选。仅能处理数据文件中已保存的路径。

复用原complete-link簇定义。新模式coarse直接检测**簇包围区域中心**，空间轴先周期展开再取范围中点；不再检测一径代表。`--cluster-label`仅影响旧模式，在新模式不参与监督、选模或标签缓存区分。新标签存为每簇的`equivalent`字段，包含选中真实路径位置、矩匹配复增益、数值秩、标签NMSE和条件数。fine容量按等效径数判断：原簇十条、二十条径不再因为真实径数大于6而排除。阶数1的矩为[1,x,y]，阶数2为[1,x,y,x²,xy,y²]；位于周期边界的空间坐标按原区域定义展开。复增益只解矩方程，禁止用信道LS替换标签增益。选择策略和随机种子进入缓存标识。

| 路线 | coarse输入 | fine输入 | simplify监督 |
|---|---|---|---|
| 旧模式direct | 原始AD两通道 | 原始AD裁patch | 无 |
| 旧模式simplify | 原始AD＋预测简化AD，四通道 | 原始AD裁patch | 每簇一径合成AD |
| 新模式direct | 原始AD两通道 | 原始AD裁patch | 无 |
| 新模式simplify | **仅预测等效AD两通道** | **预测等效AD裁patch** | 每簇最多三/六径合成AD |

AD两通道始终是实部、虚部。输入与标签使用原始完整CSI的同一RMS尺度，预测simplify输出不重新归一化。NLOS路线的原始输入指oracle/estimated LOS消除残差；标签来自真实NLOS路径，不将LOS估计误差当成目标径。all-path包含真实LOS与NLOS一起分簇。

阶段顺序：可选LOS → 可选simplify → coarse → coarse选参（多场景入口）→ fine_truth → fine_predicted。训练coarse/fine时冻结simplify；fine输入始终是网络实际预测的等效AD，不用理想等效AD代替。fine_truth只用真实区域，fine_predicted用coarse预测区域，整数扰动、上下文、背景区域及一对一匹配机制沿用现有实现。

新模式coarse每尺度每格`slots=2`个候选，每个只预测区域中心格内偏移、置信度、区域宽度；ULA每候选5个输出，旧模式8个输出。格子分配依据区域中心；解码为全局中心坐标后直接裁patch，不再输出代表径幅度或中心相对代表径偏移。不是每格输出三/六条等效径。NMS仍在中心的原生格点距离上操作。fine输出每个候选的`tau,uy,confidence,gain_real,gain_imag`，实虚部不做tanh限制；位置仍按窗口归一化并tanh。实际秩小于3/6时，其余query监督为无目标。

### Loss、选模与指标

simplify仍用实虚张量MSE；新coarse使用原focal置信度损失、5倍区域中心格内位置MSE，以及region-loss-weight倍区域宽度SmoothL1；删除代表径幅度和额外中心偏移损失。旧coarse损失保持不变。新fine使用位置代价的匈牙利匹配，所有query计算置信度BCE；仅匹配query计算位置MSE和归一化复增益实虚部SmoothL1：`BCE + 5*position + fine-complex-gain-loss-weight*complex_gain`，初始复增益权重0.2。没有额外响应loss，也没有网络复矩头。训练标签满足矩匹配，网络预测不保证严格矩匹配。

fine_truth每轮验证loss选best，默认每5轮及末轮完整检测（单独train.py的新模式也使用此节奏）；fine_predicted每轮完整验证，**按完整原始CSI平均NMSE最小选best**，旧模式仍按F1最大选best。历史保存`pipeline_f1`及`full_csi_nmse`，不会把等效标签F1解释为真实径恢复率。

- `groups`：相对等效路径标签的匹配指标。信道LOS/NLOS分组沿用真实信道属性，但不将选中等效位置的LOS属性当成物理LOS路径分类。
- `mean_clean_csi_nmse`：所有预测等效径相加，与原始目标信道比较（NLOS模式为真实干净NLOS信道）。
- `mean_full_clean_csi_nmse`：与原始完整CSI比较；NLOS模式加回oracle/estimated LOS响应，是fine_predicted的选模指标。
- `mean_equivalent_label_csi_nmse`：预测响应与离线等效标签响应比较。
- `mean_fitted_clean_csi_nmse` / `mean_fitted_full_clean_csi_nmse`：推理联合LS后的目标/完整CSI NMSE；原`mean_clean_csi_nmse`和`mean_full_clean_csi_nmse`仍是网络直接预测的结果。`mean_fitted_equivalent_label_csi_nmse`比较LS响应与离线标签响应，`fitted_amplitude_metrics`保存LS后幅度指标。predictions.jsonl保留`predicted_gain_real/imag`和`fitted_gain_real/imag`，NLOS合并系数另存`final_fitted_gain_real/imag`。
- `mean_label_approximation_nmse`：离线标签响应本身相对原始目标信道的近似误差。
- `mean_truth_region_cluster_nmse`：仅真实区域诊断，逐簇独立响应误差均值；不替代完整CSI指标。
- `matched_normalized_complex_gain_mse`：匹配成功的等效径，复增益实虚合计平方误差，按原始CSI尺度归一化。

新模式fine推理默认开启`--fit-complex-gain`，可用`--no-fit-complex-gain`关闭。固定所有预测等效位置，在原始观测复数CSI上联合拟合增益（复用现有带微小ridge的LS），不是拟合simplify输出；NLOS模式将LOS与NLOS位置合并后在完整观测CSI上联合拟合。网络输出与LS结果分别保存，LS结果不保证二阶/一阶复矩匹配。训练标签仍严格使用矩方程，训练loss不变，训练内验证/选模仍使用网络直接预测增益。LOS估计分支自身原有的系数拟合也保留。新coarse独立推理只评价区域中心匹配与成员覆盖率，不输出三/六径完整重构结果，不支持中心位置的信道LS拟合。其delay/uy误差表示区域中心定位误差，不表示真实径参数误差；无幅度指标，也不输出无物理意义的功率分层或LOS路径分类。

### 参数及入口

| 参数 | 默认 | 生效条件 |
|---|---|---|
| `--cluster-target true-paths/moment-equivalent` | true-paths | cluster-mode；统一切换标签、输入路线和fine输出 |
| `--moment-order 1/2` | 2 | 新模式；最多3/6条 |
| `--moment-selection qr/max-volume/nmse` | nmse | 新模式标签生成 |
| `--moment-exhaustive-limit` | 2000 | nmse：候选组合数不超过阈值则穷举 |
| `--moment-random-starts` | 5 | nmse：超过阈值时随机起点数，另有QR/Max-volume起点 |
| `--fine-complex-gain-loss-weight` | 0.2 | 新fine训练 |
| `--fine-max-paths` | 新模式自动3/6 | 显式设置可以更大，不能小于阶数需要的容量；旧入口默认值不变 |
| `--cluster-route direct/simplify` | direct | 两模式；现在pretrain.py也暴露 |
| `--simplify-epochs` | 10 | pretrain.py＋simplify路线 |
| `--simplify-batch-size` | 跟随batch-size | pretrain.py＋simplify路线 |
| `--slots` | 2 | coarse；pretrain.py也暴露 |
| `--cluster-delay-bins` / `--cluster-spatial-bins` | 1 / 1 | 原分簇阈值，pretrain.py也暴露 |

`train.py --epochs/--batch-size`用于其所运行阶段；pretrain.py保留各阶段epochs、batch-size。`--stop-after simplify/coarse/fine_truth/fine_predicted`支持按阶段停止，simplify停止仅适用于simplify路线。已有`--cluster-stage`、`--region-source`、`--simplify-checkpoint`、`--coarse-checkpoint`、`--init-checkpoint`支持独立阶段训练。新模式由checkpoint自动恢复，不能用旧幅度头初始化新复增益头。

```bash
# 小数据：六径等效，方法一，全流程（轮数仅为使用示例）
python multipath/tools/train.py \
  --data-dir multipath/outputs/data/city18_random \
  --cluster-mode --cluster-target moment-equivalent \
  --moment-order 2 --moment-selection nmse --cluster-route simplify \
  --model-role all-path --epochs 30 --batch-size 32 --device cuda:0

# 方法二：将上面的 --cluster-route 改为 direct；三径：--moment-order 1。
# 先准备标签（可省略，训练时自动准备）：
python multipath/tools/prepare_clusters.py \
  --data-dir multipath/outputs/data/city18_random \
  --cluster-mode --cluster-target moment-equivalent --moment-order 2

# 测试；配置及输入路线从运行目录读取，同时报告网络增益与联合LS结果
python multipath/tools/infer.py --pipeline-dir /训练时间戳目录 \
  --data-dir multipath/outputs/data/city18_random --split test \
  --conf-thres 0.3 --nms-distance 1 --fine-conf-thres 0.5 --device cuda:0

# 15场景：方法一、三径，顶层一次性调度；这里不自动启动
python multipath/tools/pretrain.py --pipeline all-path \
  --cluster-target moment-equivalent --moment-order 1 --cluster-route simplify \
  --simplify-epochs 30 --coarse-epochs 50 --fine-truth-epochs 30 --fine-predicted-epochs 30 \
  --simplify-batch-size 32 --coarse-batch-size 128 --fine-batch-size 128 --input-device gpu
```

`--pipeline estimated`继续先训练同数据集LOS网络，然后估计消除并训练NLOS流程；单独train.py使用原有`--model-role nlos --los-source oracle/estimated --los-checkpoint ...`。

输出仍为`outputs/train/<场景>/<阵列>/<方法>/<时间戳>/`，方法名带`moment1/2`和选基方法；所有阶段共用该运行目录。标签缓存仍按配置哈希区分，pretrain的原始路径、标签与区域缓存仍位于其临时目录，并沿用原清理/恢复规则。单独train的标签缓存保存在数据目录下，可通过`--cluster-label-dir`指定。`--resume-run`继续用于原目录原计划恢复，不在此次变更中增加训练轮数覆盖。

模块：`equivalent/moments.py`矩空间求解与选基，`labels.py`多径标签，`models.py`复增益头/损失/解码，`evaluation.py`重构与检测指标，`config.py`参数关联；`clusters/engine_fast.py`共用训练调度。新区域头记录`coarse_target=region-center-v1`。此前新模式的代表径coarse checkpoint与新区域头不兼容，需要重训coarse；旧true-paths checkpoint不受影响。`equivalent/coarse.py`实现区域头、loss与解码。旧入口只在新模式下转发到此实现。测试`tests/test_moment_mode.py`覆盖两条路线、oracle/estimated、推理与恢复；真实小样本检查结果放在outputs/reports中，不作为检测性能实验。


### 服务器B的tmux启动脚本

`tools/scripts/pretrain_moment_server_b_gpu2.sh`在GPU2运行六径all-path方法二；`pretrain_moment_server_b_gpu3.sh`在GPU3运行六径all-path方法一。两个脚本直接启动独立tmux会话，不需外层再包tmux。默认B路径为`/data5/renzhizhen/csiyolo`，Python为`/data5/renzhizhen/envs/lwm_dmv3_env/bin/python`；可用`CSIYOLO_PYTHON`覆盖实际环境位置。需先将更新后的项目代码同步到B，不仅复制sh。

```bash
cd /data5/renzhizhen/csiyolo
bash multipath/tools/scripts/pretrain_moment_server_b_gpu2.sh
bash multipath/tools/scripts/pretrain_moment_server_b_gpu3.sh
tmux attach -t moment_direct_gpu2
# 另一会话：tmux attach -t moment_simplify_gpu3
```

配置：simplify30轮/batch32（仅方法一），coarse50轮/batch128，fine_truth50轮/batch128，fine_predicted30轮/batch128；ULA64天线、1024子载波、128时延格点、102.4MHz；全部15场景、无噪声、全路径、不允许任意路径超窗；三/六径中本脚本默认六径，NMSE选基。GPU可见性分别固定2/3，进程内均为cuda:0。临时数据默认`/data5/renzhizhen/csiyolo_tmp/multipath_pretrain`，两个运行各用独立子目录；最终结果在项目outputs/train内。脚本不自动测试，训练后另行选参和测试。脚本末尾参数可覆盖Python选项，例如`--coarse-batch-size 256 --fine-batch-size 256`，方法一还可加`--simplify-batch-size 256`（需在目标GPU验证峰值显存与速度）；环境路径通过CSIYOLO_*变量覆盖。已有同名tmux会话时不会覆盖或终止它。

### 多场景 coarse 加速与原目录恢复

`pretrain.py` 和 `pretrain_parallel.py` 的 coarse 训练与验证 loss 每轮都计算，仍按验证 loss 选 best.pt，每轮保存 last.pt。默认 `--coarse-eval-every 5` 只在第 5、10、… 轮及最后一轮计算完整检测指标。设为 1 恢复逐轮评价。`val_metrics_last.json` 的 epoch 从 0 开始，未评价轮次的日志省略 cluster_f1。

- `--input-device gpu` 让 coarse 使用设备端批量 CSI 合成、归一化、FFT 和截断。CPU 保留射线读取、标签、匹配和 NMS。direct 和 simplify 都支持。训练 batch 和损失权重不变。CPU/GPU 浮点结果可能略有差异。
- `--gpu-input-batch-size 32` 控制合成分块，`--coarse-eval-batch-size 128` 控制检测评价与扫描前向批量。显存不足可单独调小，训练 batch 不变。
- 扫描在 best.pt 上按原顺序比较 3 个置信度和 3 个 NMS。每批一次网络前向，每个 NMS 复用最低阈值下按分数排序的候选。仅累计选参用的 all 组和区域覆盖率。每约 5000 条验证信道原子更新 coarse/sweep_progress.json，恢复后从上次保存位置继续，写完 coarse_selection.json 后清除进度。兼容历史已完成组合。
- `--progress-batches 200` 控制 coarse 和 fine 的进度打印。prepare_host_s 和 compute_host_s 是主机计时，包含同步等待，不能直接当作 CUDA 内核耗时。detection_seconds 是完整检测评价耗时。

并行任务停止并确认原目录没有活跃 worker 后，可执行

```bash
python -u multipath/tools/pretrain_parallel.py --resume-run "$RUN" --input-device gpu --gpu-input-batch-size 32 --coarse-eval-every 5 --coarse-eval-batch-size 128
```

并行恢复允许显式覆盖以上五个计算参数，记录在 lifecycle.json 的 resume_options。已有字段默认沿用，老运行缺少的两个 coarse 评价参数采用 5 和 128。launch_args.json 保留首次启动配置。已完成阶段跳过，未完成阶段从 last.pt 后一轮继续。中断时尚未保存的轮次需要重跑。

### 固定GPU的coarse / fine_truth并行调度

可选入口`tools/pretrain_parallel.py`复用`pretrain.py`参数、数据准备与现有训练实现，目前支持`--pipeline all-path`。原`pretrain.py`顺序执行不变。每次入口继承同一个CUDA_VISIBLE_DEVICES，两条分支固定在同一张GPU，不跨任务调度。

- direct：准备原始路径与全部训练/验证标签 → 同时启动coarse（结束后接参数扫描）和fine_truth → 两者都结束 → fine_predicted。
- simplify：先完成simplify，再运行上面的并行部分。两条分支各自加载冻结的同一simplify/best.pt。
- fine_truth不加载coarse；fine_predicted加载coarse/best.pt、所选扫描参数和fine_truth/best.pt。
- 两个进程独立设置固定seed，不保证与顺序训练的随机数消耗和最终权重逐位一致。

```bash
cd /data5/renzhizhen/csiyolo
# GPU2：方法二；GPU3：方法一。脚本自动创建tmux。
bash multipath/tools/scripts/pretrain_moment_parallel_server_b_gpu2.sh
bash multipath/tools/scripts/pretrain_moment_parallel_server_b_gpu3.sh
# 查看调度总进度
tmux attach -t moment_direct_parallel_gpu2
tmux attach -t moment_simplify_parallel_gpu3
```

默认coarse/fine batch均128，simplify batch32；保持之前50/50/30轮（方法一另有simplify30轮）。单卡并行会叠加显存、CPU和磁盘开销，未在服务器B验证加速比，不默认将两个并发分支都提高到256。需要尝试时在启动命令末尾传`--coarse-batch-size 256 --fine-batch-size 256`，方法一另可传`--simplify-batch-size 256`；既有顺序任务不会自动停止，不要在同一GPU无意叠加顺序与并行实验。

路径沿用B脚本配置：项目`/data5/renzhizhen/csiyolo`、环境`/data5/renzhizhen/envs/lwm_dmv3_env/bin/python`、场景`/data5/renzhizhen/scenarios`、临时数据`/data5/renzhizhen/csiyolo_tmp/multipath_pretrain`。方法目录追加`_parallel`，每次一个时间戳。阶段checkpoint仍直接位于`coarse/`、`fine_truth/`、`fine_predicted/`（及可选simplify），没有复制多套ckpt。

父进程独占写总`workflow.json`、`run_args.json`和`lifecycle.json`。`scheduler/<阶段>/process.log`是该子进程的完整控制台输出，`<阶段>/run.log`与`history.jsonl`仍是原有逐轮指标。观察批次进度：

```bash
tail -f /具体运行目录/scheduler/coarse/process.log
tail -f /具体运行目录/scheduler/fine_truth/process.log
```

标签由准备进程一次生成并提交，其后训练子进程以SQLite只读连接共享；每个worker的流程元数据写在自己的scheduler子目录。两条分支都退出后才运行后续阶段，整个流程成功后统一删除临时数据。任何分支失败会停止另一条分支，保留临时数据供恢复；正常SIGINT/SIGTERM也先停止子进程，不提前删除正在读取的数据。

恢复必须使用**并行入口**，不要使用原顺序入口恢复该目录；不改batch或轮数，已完成阶段跳过，未完成阶段从last.pt继续。`--resume-run`只适用于此入口创建的目录，不接管已有顺序运行：

```bash
CUDA_VISIBLE_DEVICES=2 /data5/renzhizhen/envs/lwm_dmv3_env/bin/python \
  multipath/tools/pretrain_parallel.py --resume-run /GPU2原并行运行目录
```

可用原`pretrain.py --evaluate-run /已完成并行运行目录`重新准备数据并独立测试；推理也可继续使用标准infer.py入口。`--stop-after`保留原含义：coarse停止时只跑coarse与扫描；fine_truth停止时等待coarse扫描和fine_truth均完成；simplify停止只适用于方法一。


## 多场景 true_grid 预训练（推荐入口）

### Fine批处理与短基准测试

可选 `--input-device cpu|gpu`，默认cpu。gpu用于coarse训练、验证、扫描和fine训练及验证loss的输入生成：CPU读路径和标签，GPU分批合成完整CSI、计算完整RMS、按已预生成LOS参数消除、FFT/IFFT及128格截断，随后裁patch。同一训练batch的重复信道只合成一次。`--gpu-input-batch-size 32` 限制一次合成的信道数，不改变fine的batch大小或优化器更新次数；通过批量矩阵乘法避免展开“信道×路径×天线×子载波”四维贡献。GPU使用双精度相位、complex64矩阵乘法与FFT，数值有浮点差异，非逐位复现。estimated要求无噪声且LOS表已准备；direct/oracle支持按原CPU随机种子产生配对噪声。fine完整检测评价及LOS预生成仍保留原CPU输入流程。

短测命令加 `--input-device gpu` 会在同一进程依次对比当前CPU输入（timings中mode=fast）和GPU输入（mode=gpu），而不是旧网络。示例：

```bash
CUDA_VISIBLE_DEVICES=1 python multipath/tools/benchmark_fine.py \
  --run /原运行目录 --batch-size 128 --batches 2 --input-device gpu
```

在确认旧进程停止后，原目录加速恢复命令可附加 `--fine-batch-size 128 --input-device gpu`；输入后端和合成子批大小会记录到run_args与恢复日志。


`tools/pretrain.py` 使用 `clusters/engine_fast.py`；旧入口完整保留为 `tools/pretrain_legacy.py`，仍调用原 `clusters/engine.py`、原fine模型和损失。已启动的训练不会自动切换到新实现，不要在旧进程仍写入目录时对同一目录启动恢复。输出目录层级、阶段目录和checkpoint命名保持不变，模型权重键兼容。

训练及验证loss使用精简的 `loss_observation()`：保持输入CSI、完整信道RMS、配对噪声和目标标签不变，省去仅供评价的干净NLOS/真实LOS响应等；得到角时延图后释放observed数组，训练样本缓存只保留图像及标签。检测/重建评价仍走完整observation，缓存key区分这两种用途。不是按epoch是否评价来切换整个epoch。estimated在开始coarse/fine前预生成当前train/val全部信道的LOS参数表。

新实现：fine卷积按batch补零，每层SiLU后清零补齐区域；编码完成后只保留有效格点，Transformer及loss权重保持不变。补齐膨胀超过 `--fine-padding-ratio 2` 或总格点超过 `--fine-padded-cells 262144` 时递归按各轴尺寸拆分卷积计算组，不改变训练batch的成员或更新次数。单个patch超过预算仍单独处理，预算不是显存硬上限。

fine_truth每轮验证loss并选best；`--fine-truth-eval-every 5` 控制完整检测指标频率，最后一轮必评，完整评价不运行coarse。fine_predicted仍每轮按完整级联F1选best。完整评价按信道将多个区域一起送入fine；不跨信道改变匹配。匈牙利代价按batch一次传到CPU，仍逐样本精确匹配。

无噪声estimated在coarse/fine训练前，按信道顺序为train和val分别批量预生成LOS估计参数表。`--los-prepare-batch-size 128` 控制LOS网络前向batch（独立于LOS训练batch和fine batch），LS复增益仍逐信道求解。表位于临时数据 `paths/los_tables/<配置指纹>/`，含 `values.npy`、`status.npy`、`manifest.json`。float64参数列为方向/时延参数、复增益实虚部、置信度；状态0=待生成，1=无LOS或无有效预测，2=有效预测。ULA每信道约41字节数值存储，百万信道约39MiB，不保存完整CSI。

表指纹包含LOS checkpoint内容、物理配置、数据索引和有序信道/输入路径选择。完成的行自动跳过；先flush数值再flush完成标记，中断后补算未完成行。训练用当前数据视图的整数行号读取memmap，不查询SQLite、不解析每条估计的JSON，也不再运行LOS前向。每扫描10000信道打印进度；恢复时重新核对指纹/状态，有一次线性扫描成本。原有按需SQLite缓存不会迁移，第一次使用新表需要预生成。表随原临时目录在成功结束后清理。有噪声且输入随epoch变化时禁用静态表，保持原逐次估计。all-path没有此准备步骤。独立加速推理会为实际推理split准备对应的表，不提前接触测试集。


`--fine-sample-cache 128` 限制每个train/val对象保留的最近信道输入数量（CPU内存，包含本次observation所需数组），同信道区域复用合成结果与角时延张量；设0关闭。它不是全数据缓存，随机训练命中率可能低，顺序验证更容易命中。不同区域仍分别裁剪。缓存大小不会随着epoch增长。

`--progress-batches 200` 默认在fine每个split首batch及每200batch打印进度、输入准备/计算主机侧累计时间、缓存命中数；0仅保留首batch。主机计时存在GPU异步重叠，不等同于精确GPU耗时。每轮loss验证完成还会打印是否进入检测评价的提示。`val_metrics_last.json` 中fine_truth的epoch指出最近一次检测评价轮次，不一定是最新训练轮次。

现有原目录恢复可显式增加 `--fine-batch-size 128`，只修改两个fine阶段的batch；覆盖项和执行版本会记录到总日志和run_args。原launch_args保留，新执行设置以run_args及日志为准。增大batch改变更新次数，不保证复现旧训练轨迹。

只做少量真实区域测试，不训练完整epoch、不写入原运行目录：

```bash
CUDA_VISIBLE_DEVICES=1 python multipath/tools/benchmark_fine.py \
  --run /原运行目录 --batch-size 128 --batches 2
```

需要原临时数据、fine_truth区域清单和视图仍存在。基准随机抽取真实区域，比较旧/新输入准备、前向、匹配loss、反向及更新耗时，GPU分段同步；estimated新基准会先为抽中的信道生成LOS表，准备耗时单独写入los_preparation.json，不计入训练batch耗时；这不是全量准备。重复相同区域第二遍可观察输入图像缓存，但不代表真实全轮缓存命中率。使用相同初始化的新fine模型，不改变训练权重。结果写入 `outputs/benchmark/场景/ula/原方法_fine_benchmark/时间戳/`，包括参数和timings.json。峰值是PyTorch allocated/reserved显存，不包括CUDA上下文及其他进程；短测试不保证罕见大patch的显存峰值。共享GPU时耗时只能作为参考。

### 在原目录恢复中断的运行

`tools/pretrain.py --resume-run /原运行目录` 读取原目录的 `launch_args.json`、`run_args.json` 和 checkpoint，保留原配置、输出目录及训练计划。不必重复指定 pipeline、轮数、batch size；恢复时以保存配置为准，GPU由 `CUDA_VISIBLE_DEVICES` 或原来的两个sh脚本选择。普通的新建运行命令行为不变。

- 复用原临时数据并核对索引哈希；临时数据已删除时按原配置重新生成并核对。发现部分分片缺失则明确报错，不静默使用不完整数据。
- LOS/coarse/fine各阶段以 `last.pt` 的已完成轮数判断是否跳过。未完成阶段恢复模型、优化器和学习率，继续到原定总轮数；阶段之间加载 `best.pt`。旧簇checkpoint未保存随机数状态，因此恢复不能保证与从未中断的运行逐位一致；新checkpoint保存Torch随机数状态。
- coarse扫描读取 `coarse_selection.json` 和总 `run.log` 中的完整结果，只补缺失配置。已有6组时仅补剩余3组，仍在全部9组中选最佳参数。
- 总 `run.log` 追加恢复说明及新输出。阶段 `history.jsonl` / `run.log` 仅保留checkpoint已完成轮次，再追加；`best.pt` / `last.pt`继续按原规则更新，两个fine阶段仍各自保存。原 `launch_args.json` 保留。
- 恢复流程成功后删除该运行的临时数据；恢复过程中再次失败/中断时保留临时数据，方便再次使用同一命令。这只针对 `--resume-run`，普通新运行的清理规则不变。原生崩溃仍可能来不及更新lifecycle状态，续跑不依赖该状态判定已完成轮数。

```bash
PYTHONFAULTHANDLER=1 bash multipath/tools/scripts/pretrain_true_grid_gpu0.sh --resume-run /allpath原运行目录
PYTHONFAULTHANDLER=1 bash multipath/tools/scripts/pretrain_true_grid_gpu1.sh --resume-run /estimated原运行目录
```


```bash
conda activate lwm_dmv3_env
bash /home/zhizhen/csiyolo/multipath/tools/scripts/pretrain_true_grid_gpu0.sh
```

两条流程可分别在两张GPU上运行：

```bash
# GPU0：完整信道检测
bash /home/zhizhen/csiyolo/multipath/tools/scripts/pretrain_true_grid_gpu0.sh --pipeline all-path
# GPU1：多场景LOS训练→冻结LOS估计消除→NLOS coarse→fine_truth→fine_predicted
bash /home/zhizhen/csiyolo/multipath/tools/scripts/pretrain_true_grid_gpu1.sh --los-epochs 10
```

新增 `--pipeline all-path|estimated`、`--los-epochs`（10）、`--los-lr`（0.001）、`--los-batch-size`（32）。estimated版从同一数据集train中含LOS的信道训练单LOS检测器，以val loss选择los/best.pt；LOS训练目标不受20dB目标门限影响，输入保留全部路径。冻结后训练、验证、最终推理都使用估计残差；NLOS目标仍按消除前完整信道最强径的20dB范围定义。仍假设已知LOS是否存在，不训练分类器，也不使用oracle NLOS预训练。两条流程使用相同seed、样本过滤和划分，临时目录各自独占，各自结束清理，不会互相删除。并行会同时读取原始数据、消耗两份CPU内存和临时磁盘，不意味着两张GPU可共享这些数据副本。

消除版永久目录方法名为 `cluster_param_estimated_medoid_pretrain`，同一时间戳下增加 `los/`（best.pt、last.pt、history.jsonl、配置与样本统计）及los_training.json；后续coarse/fine的workflow参数记录冻结LOS权重路径。`--evaluate-run`会恢复原训练的pipeline，并继续使用该目录保存的LOS权重。

统一入口为 `tools/pretrain.py`。默认物理GPU0，ULA64、1024子载波、102.4MHz、128时延格、3.5GHz，方法二+medoid_ls、all-path。全方向、全部原始径进入CSI，20dB内径为目标，不消除LOS、不加噪声。当前采样复用lwm_adpl的15个场景和true_grid用户行范围：O1 BS4，其他BS1；不沿用LWM的32天线、-135度朝向或最多20径限制。程序直接读取原始射线，不生成全量CSI。

每场景打印原始记录、非空记录、超过128格窗口而被排除的记录、最终有效记录。默认只在20dB目标径超窗时排除整个信道；仅弱径超窗仍保留全部输入路径。最终按有效数据随机70/20/10划分，seed42；保存样本身份。实际数量由完整路径和窗口约束决定，不保证与LWM历史1142442完全相同。启动逐场景验证原始频点为3.5GHz，不重标记其他频率数据。

训练流程：coarse 10轮→固定coarse/best.pt在验证集搜索confidence=[0.1,0.3,0.5]、NMS=[0.5,0.75,1.0]→最高簇F1配置→fine_truth 5轮→fine_predicted 5轮。细分容量8、宽度32、batch32、lr0.001；该入口默认每阶段余弦衰减至初始lr的10%，旧train入口仍保持原学习率。默认每轮使用完整验证集；--val-sample-num可明确改为固定验证子集。细分阈值默认0.5，不自动扫描。默认只训练及验证。

| 参数 | 默认 | 用途 |
|---|---|---|
| --temp-root | /tmp/multipath_pretrain | 本次独占临时目录的父目录 |
| --output-dir | multipath/outputs | 永久结果根目录 |
| --coarse-epochs | 10 | coarse轮数 |
| --fine-truth-epochs / --fine-predicted-epochs | 各5 | 两个细分阶段轮数 |
| --batch-size / --threads | 32 / 2 | 默认批大小、CPU线程 |
| --coarse-batch-size / --fine-batch-size | 未指定 | 分别覆盖coarse及两个fine阶段的batch；省略继承batch-size |
| --fine-max-paths / --fine-width | 8 / 32 | 细分容量与通道宽度 |
| --lr / --lr-schedule | 0.001 / cosine | 学习率和constant/cosine调度 |
| --stop-after | fine_predicted | 可选coarse/fine_truth/fine_predicted |
| --prepare-only | 关闭 | 只做完整数据准备统计，随后清理临时数据 |
| --test-after | 关闭 | 训练后按固定阈值测试，计算完整空频CSI的LS NMSE |
| --evaluate-run PATH | 无 | 根据已有训练目录重建临时数据并测试，完成后清理 |
| --scenarios | 15场景全部 | 可显式选择场景子集 |

正常结果目录：`outputs/train/deepmimov3_true_grid15/ula/cluster_param_allpath_medoid_pretrain/YYYYMMDD_HHMMSS/`。包含launch_args.json、run_args.json、run.log、workflow.json、coarse_selection.json、cluster_size_counts.json、各阶段best.pt/last.pt/history.jsonl/val_metrics_last.json；data/内保存data_summary.json和压缩sample_ids.jsonl.gz；lifecycle.json记录临时目录、清理状态及临时数据字节数。子集实验场景标记为deepmimov3_subset。

临时目录：`/tmp/multipath_pretrain/YYYYMMDD_HHMMSS_<随机后缀>/`，含paths/、磁盘簇标签、数据视图和proposals/。路径分片有限缓存；标签用SQLite；元数据/区域用JSONL+紧凑字节偏移索引，避免全量Python记录字典。每个batch才合成CSI，不保存全量CSI或patch。正常退出、可捕获异常、Ctrl+C/SIGTERM均删除本次临时目录；SIGKILL/断电不保证清理。原始scenarios及旧数据不动。保留日志、权重、指标及压缩样本身份是必要的实验成果，不属于自动删除的缓存。

后续独立测试（会按原配置重新读取路径、恢复同一划分，未做测试集参数选择）：

```bash
bash /home/zhizhen/csiyolo/multipath/tools/scripts/pretrain_true_grid_gpu0.sh \
  --evaluate-run /完整训练时间戳目录
```

测试结果位于outputs/test对应场景/ula/方法/时间戳，完整CSI按需重建计算NMSE。自动清理意味着不能直接使用checkpoint中已删除的临时data_dir；独立推理应使用上述重建入口。没有保存原始场景副本；源数据移动或变化可能导致指纹检查失败。当前不会自动从中断轮次续训，重新运行训练命令会创建新实验。

## 入口与文件职责

| 文件 | 功能 |
|---|---|
| tools/prepare.py | DeepMIMO 数据转换与划分 |
| tools/prepare_sionna.py | Sionna 射线生成与保存 |
| tools/prepare_clusters.py | 按阵列分辨率构造簇和等效标签 |
| tools/train.py | 基线或簇流程训练入口 |
| tools/infer.py | 独立 coarse / fine / 基线推理；split 指定评价集合 |
| tools/sweep_cluster_coarse.py | 验证集 coarse checkpoint、阈值、NMS 搜索 |
| tools/train_fine_selected.py | 按各组最高验证 F1 接续 ULA 细分训练 |
| tools/plot_coarse_gallery.py | 已保存 coarse 验证结果的密集径图集 |
| data/physics.py | 空频域合成、角时延变换与增益拟合 |
| data/dataset.py | 路径数据加载、筛选、归一化、LOS 消除 |
| clusters/labels.py | 簇划分与等效径标签 |
| clusters/models.py | simplify / coarse / fine 网络与损失 |
| clusters/patches.py | 可变大小原生网格 patch 裁剪与解码 |
| clusters/engine.py | 多阶段训练、区域准备与级联评价 |

## 方法路线与 LOS 处理

方法一：输入 CSI → simplify → coarse（同时输入原始与简化张量）→ 在原始输入裁剪 patch → fine。

方法二：输入 CSI → coarse → 在原始输入裁剪 patch → fine。

细分训练先用真实区域及整数扰动训练 fine_truth，再用冻结 coarse 的实际预测区域训练 fine_predicted。推理仅加载最终细分头，不串行使用两个 fine 网络。

| 参数 | 训练与默认推理输入 |
|---|---|
| --model-role all-path | 完整信道，检测全部目标 |
| --model-role nlos --los-source oracle | 真值 LOS 消除后的 NLOS 信道 |
| --model-role nlos --los-source estimated --los-checkpoint PATH | 冻结 LOS 网络估计消除后的残差 |

oracle 训练默认仍以 oracle 验证和推理，不自动切换 estimated。独立推理可以显式覆盖 --los-source estimated 并提供 LOS 权重，这是跨输入分布评价，必须单独标注。历史目录后缀 cancel 对簇流程只是 estimated 的命名，不代表 oracle 预训练。旧版非簇 cancel 流程则包含 oracle 权重初始化和 estimated 微调。

训练使用 train；checkpoint 和阈值选择使用 val；固定配置后才评价 test。outputs/test 是推理输出目录名称，不代表其中全部结果都来自测试集，必须查看 run_args.json 的 split。

## 数据生成与物理约定



## 已固定的物理约定

- city18 原始载频为 3.5 GHz；带宽 **102.4 MHz**，1024 子载波、100 kHz 间隔。原生时延格点 9.765625 ns，保留前128格，窗口上界1.25 μs。绝对时延，不减首径时延。
- 单天线 UE、BS 下行阵列，采用 BS **AoD**。原始 AoA/AoD、相位、功率、时延、LOS标记等仍保存在路径分片中。
- ULA 默认64阵元沿 y；UPA 默认8×8位于 yz 平面，均为半波长间距。阵列前向为全局 +x，显式保留 ux≥0 路径并重新合成，空链路排除。可用 `--bs-shape 16 16` 增大UPA。
- `uy=sin(theta)sin(phi)`、`uz=cos(theta)`，theta为天顶角。UPA检测 `(delay,uy,uz)`，前向条件下可转回两角：`theta=acos(uz)`、`phi=atan2(uy,sqrt(1-uy²-uz²))`。ULA只估计等效uy。
- 信道约定：`H[y,z,k]=Σ g_l/sqrt(K) exp(+jπ(y uy_l+z uz_l)) exp(-j2π k B/K tau_l)`。`g=sqrt(10^((Prx_dBm-Ptx_dBm)/10)) exp(j phase)`，不重复加载频相位。
- 空间FFT、频率IFFT、空间fftshift；输入是实部/虚部两通道：ULA `[2,64,128]`，UPA `[2,8,8,128]`。原始CSI为 `[Ny,Nz,1024]`。
- 默认只保留距前向最强径20 dB以内的路径并重新合成；`--power-threshold-db none` 使用全部前向路径，10/30可作消融。原始分片保留被筛路径，不覆盖原始数据。`--max-paths` 超限排除整个样本，不截断最强若干径。
- 超出时延窗口的链路整体排除并计数；空间区域划分train/val/test，同UE不同BS属于同一split；分界默认留2.5m缓冲区；也可在prepare时选择random按信道随机划分。

## 从数据到训练、推理的完整流程

1. `prepare.py`读取原始MAT路径与BS/UE元数据，排除原始空信道和无前向径信道；合格记录仍保存其全部原始路径。记录路径分片位置、split和来源ID，不保存全部CSI张量。
2. Dataset按split选择记录，再做前向、相对功率、径数、时延窗口和可分辨性筛选。功率/前向筛选后的路径同时用于合成与标签；不会在输入里留下未标注的被筛路径。可分辨性条件是每对路径至少有一个参数轴距离≥1个原生格点。
3. 用筛选后的参数合成H。direct保留LOS和NLOS；oracle仅减去已知真实LOS复分量，标签也只保留NLOS。网络没有LOS/NLOS分类输出，LOS标记用于LOS训练样本筛选、已知状态分流、oracle操作及评价分组。分组径数/近邻标记仍按消除前视图确定；`stats.py`也统计消除前视图。
4. 可选复高斯白噪声；训练噪声种子随epoch变化，验证与独立推理固定。以加噪后、消除前完整观测CSI的RMS归一化。空间FFT、频率IFFT、空间fftshift，截取从零开始的时延窗口。分离实部、虚部形成输入；并非只输入幅值高亮图。
5. 网络前向：2通道输入→多核卷积块→两次步长2下采样→上采样并拼接编码特征→再融合到较粗尺度→三尺度检测头。块使用1×1投影、3/5深度卷积分支、残差、GroupNorm及SiLU。空间周期padding，时延零padding。
6. `hidden-width=w`是最细层的特征通道数，三个层级为w/2w/4w。`slots=S`是每尺度每格的候选路径容量，既不是总径数，也不是物理簇数。三个尺度都监督完整真值集合，推理时再跨尺度去重。维度D=2（ULA）或3（UPA），每slot输出D个位置logit、1个存在性logit，以及可选1个log幅度。输出形状为`[batch,S,D+1+amp,*scale_grid]`。默认ULA网格分别64×128、32×64、16×32；UPA分别8×8×128、4×4×64、2×2×32。
7. 训练标签位置换算到每尺度格点，将同格真值与slot按位置代价做匈牙利匹配。位置sigmoid为格内偏移。超过S的同格目标在该尺度不能全部监督，计入overflow；其他尺度可能仍能分开，评价时不会因此删掉真值。
8. loss为`L_obj + 5 L_pos + 0.2 L_amp`，三尺度相加。存在性是focal BCE（alpha正0.25/负0.75，gamma=2，按该尺度正slot数量归一化，至少为1）；位置是匹配slot偏移的MSE；幅度是`log(|g|/scale)`的SmoothL1。幅度分支关闭时没有幅度loss。空目标仅产生存在性loss。这些权重目前写在代码中，没有CLI开关。
9. 训练采用AdamW、梯度裁剪10；验证执行相同前向/loss但不更新权重。best按验证loss选取，不按AP选取。训练阶段不做NMS、复系数LS或评估匹配来计算loss。
10. 独立推理复用预处理和网络前向；sigmoid得到置信度和格内偏移，解码为物理参数，合并三尺度，筛掉UPA方向圆盘外候选，按置信度排序、距离NMS、限制最多检测条数。`params`顺序ULA为`[tau_seconds,uy]`，UPA为`[tau_seconds,uy,uz]`；幅度输出是log幅度，物理幅度需乘回scale。
11. 可选复数LS：固定网络预测的时延与方向，把对应空间/频率导向响应构成A，在未归一化复CSI上拟合`h≈A g`，以带微小正则的Gram方程求解。它不修正预测时延/方向。新增estimated流程另在NLOS检测前对LOS候选进行单径复系数拟合。再用拟合g合成CSI；报告相对无噪目标CSI的NMSE。
12. 评价用真值与预测做带容差的一对一匹配：TP/FP/FN、P/R/F1、径数误差和匹配条件下参数误差；AP另用置信度顺序的逐预测匹配，不能把AP的匹配结果与汇总匈牙利匹配混为一谈。

## Sionna RT 城市单跳数据：初期2000条

状态：已使用用户安装的`sionna_env`在GPU 1生成2000条Munich单跳信道。数据、统计、ULA/UPA图集均位于同一目录，详见[本次数据分析](outputs/data/sionna_munich/paths/20261028_154849/ANALYSIS.md)。没有修改任何conda环境。

### 独立安装与环境检查

```bash
conda create -n sionna_env python=3.11 pip -y
conda activate sionna_env
cd /home/zhizhen/csiyolo
python -m pip install -r multipath/requirements-sionna.txt
python multipath/tools/prepare_sionna.py --check-env --backend cuda
```

固定Sionna RT 2.2.0，其依赖由pip解析安装；不安装完整sionna/PHY、TensorFlow或PyTorch。当前DeepMIMO v3环境NumPy=1.23.5、SciPy=1.13.1、Matplotlib=3.9.2，低于这版RT的依赖要求，因此不要在原环境直接pip install。CPU检查使用`--backend cpu`（需要LLVM可用）。GPU 1的CUDA后端已通过实际运行验证。现有`sionna_env`无需重新创建或安装。

### 生成命令

```bash
conda activate sionna_env
cd /home/zhizhen/csiyolo
CUDA_VISIBLE_DEVICES=1 python multipath/tools/prepare_sionna.py \
  --scene munich --frequency-hz 28000000000 \
  --num-samples 2000 --batch-size 64 --backend cuda \
  --samples-per-src 1000000 --max-num-paths-per-src 1000000 \
  --scenario-root /home/zhizhen/scenarios
```

初次排查可用`--num-samples 8 --batch-size 8 --max-candidates 1000`，确认位置采样和CFR验证，再生成2000条。GPU编号由CUDA_VISIBLE_DEVICES指定，不使用PyTorch的--device。

生成流程：`tools/prepare_sionna.py → CitySampler → PathSolver → extract_raw → storage.prepare_records → .npz分片/index/manifest → generation_stats.json/ANALYSIS.md/overview.png`。所有输出位于`outputs/data/sionna_munich/paths/YYYYMMDD_HHMMSS`。内置场景几何从独立环境的包资源复制到`/home/zhizhen/scenarios/sionna/munich`；没有主动下载新城市。

保存的路径数据可以直接由原环境的`stats.py / visualize.py / train.py`读取，不需要在训练环境安装Sionna。例：将DATA_DIR设为生成器打印的实际绝对目录。

```bash
conda activate lwm_dmv3_env
cd /home/zhizhen/csiyolo
DATA_DIR=/home/zhizhen/csiyolo/multipath/outputs/data/sionna_munich/paths/实际时间戳
python multipath/tools/stats.py --data-dir "$DATA_DIR" --array ula
python multipath/tools/stats.py --data-dir "$DATA_DIR" --array upa --bs-shape 32 32
python multipath/tools/visualize.py --data-dir "$DATA_DIR" --array ula --plot-num 8
python multipath/tools/visualize.py --data-dir "$DATA_DIR" --array upa --bs-shape 32 32 --plot-num 8
```

### 初期设置与参数

- Munich真实城市几何，28GHz；一个BS位于官方教程坐标`[8.5,21,27]`m。默认在x/y均为[-150,150]m内均匀采样，UE离地1.5m。
- 向下发射几何探测射线，仅保留首先命中接近ground-z的地面位置，排除屋顶、建筑占据的XY位置；当前针对平坦地面的城市初试，非通用室内/山地采样器。
- 固定`max_depth=1`，允许LOS、一次镜面反射，关闭漫散射、透射和绕射。静态，不设置速度；保存Doppler字段，预期为零。一次反射不等于每信道最多一条路径。
- 单天线各向同性V极化BS/UE参考响应，synthetic_array=True。先存参考点增益和几何，后续复用项目阵列公式合成ULA/UPA，不存1024阵元的完整CSI。
- `--bs-yaw-deg`默认0：阵列前向全局+x；保存的AoD转换到这个固定阵列局部坐标。AoA仍为全局角，额外保留全局AoD方位角。只支持水平yaw旋转，不包含俯仰/滚转。
- `--num-samples 2000`表示非空且存在前向路径的源信道数；20dB及1.25μs时延窗口是在Dataset视图中处理，最终训练数可能小于2000。`--max-candidates`默认50000；不足目标时保存部分数据并明确标记complete=false，不声称已完成2000条。
- `--samples-per-src`是射线搜索预算，`--max-num-paths-per-src`是每个发射源的候选/路径缓冲预算，都不是每个UE的top-K。若预算太小可能漏径，初试后可提高射线数检查统计稳定性。
- `--frequency-hz`、`--tx-position`、`--rx-bounds XMIN XMAX YMIN YMAX`、`--ue-height-m`、`--ground-z`、`--ground-tolerance-m`控制几何配置；默认坐标仅针对Munich，换城市应重新选择。
- `--shard-size`默认512；`--split-mode random`、`--split-ratios .8 .1 .1`、`--seed 42`。spatial模式还使用`--split-gap-m 2.5`。
- 公共输出参数为output-dir、scene-tag、method、run-id；不增加无关的训练分支。全部参数可用--help查询。

### 保存字段与验证

前8列兼容当前DeepMIMO视图：相位°、绝对时延s、接收功率dBm、AoA方位/天顶°、局部AoD方位/天顶°、LOS标记。后7列：单次交互点xyz（全局m）、交互类型、物体ID、Doppler Hz、全局AoD方位°。LOS没有交互点，xyz以0占位、object_id=-1，必须结合LOS/interaction_type使用。物体ID仅标识本次加载的合并场景，不应跨场景比较。

通过`paths.cir(normalize_delays=False, out_type='numpy')`获取基带复系数，已经包含载频相位，不能再乘一遍载频时延项。接收功率=Ptx+20log10|g|；当前统一CSI公式另有1/sqrt(K)，对照原生CFR时需还原此约定。

每批使用所有原始径在5个频点重建参考单天线CFR，与原生Sionna的未归一化CFR对照；并检查BS→交互点→UE折线长度与c×时延。这个对照验证字段/基带相位/时延转换，不等同于已经验证原生大阵列的阵元排序。

### 自动统计与后向处理

ANALYSIS.md与generation_stats.json包含：采样/排屋顶/空信道/仅后向信道/有效保存数量；原始、前向、前向+20dB的LOS计数与1/2/3/...径数分布；路径功率分位数；后向路径数量比例和逐信道后向功率比例；各批时间、有效信道/s；CFR与几何一致性误差。overview.png含径数分布、功率直方图、UE位置LOS/NLOS散点图。

原始统计分母包含已检查的空/后向全空样本，保存样本统计分母不同，JSON备注明确区分。不会把“为了收集2000条有效样本而额外采样的位置”误报为最终训练样本。

后向路径不会悄悄翻转成前向标签。保留所有原始径，再由Dataset筛前向后重合成。若损失较大，可调整固定BS朝向/覆盖区域，或后续按多个固定扇区分别采集；不能按每个UE随意改变朝向却不记录坐标转换。路径功率和没有相干交叉项，不等于CSI总能量。

官方依据：[路径API](https://nvlabs.github.io/sionna/rt/api/paths.html)、[求解器](https://nvlabs.github.io/sionna/rt/api/paths_solvers.html)、[Munich教程](https://nvlabs.github.io/sionna/rt/tutorials/Introduction.html)、[依赖版本](https://github.com/NVlabs/sionna-rt/blob/main/pyproject.toml)。

数据生成后可运行`python multipath/tools/analyze_dataset.py --data-dir 数据目录`，在原数据集目录中保存analysis.json、补充ANALYSIS.md及gallery/ula、gallery/upa样本图集，不另建分散的统计目录。该分析入口使用lwm_dmv3_env。

### 数据标签：按当前观测配置划分路径组

每条有效径最初是一个集合。以原生傅里叶格点距离衡量接近程度，时延距离为`B*abs(dtau)`，
空间距离为方向余弦的周期最短距离乘`N/2`。每次合并完整跨度最小的一对集合，且合并后的任意两径都必须满足：
时延距离严格小于`--cluster-delay-bins`，每个空间轴距离严格小于`--cluster-spatial-bins`。
相同距离按路径索引确定顺序；A靠近B、B靠近C不代表允许把相距很远的A/C合并。
单径集合也保留，细分时监督它只输出一条径。

| 标签选项 | 位置 | 复增益 |
|---|---|---|
| `strongest_ls` | 簇内最强真实径的位置 | 固定位置，对该簇复响应做单径LS |
| `medoid_ls`（默认） | 到其他成员归一化欧氏距离之和最小的真实径 | 同上；位置不移动 |
| `virtual_ls` | 在簇范围外扩0.5格内连续优化，UPA约束有效方向圆盘 | 解析单径LS；比较多个初值，保留不劣于medoid的解 |
| `power_weighted` | 按各成员 `abs(gain)**2` 加权的原始时延与空间频率算术均值 | `sum(gain)` 相干求和，绝不进行LS |

相同位置两径的等效系数是复数相加，不是功率相加。单径组直接保留原始位置和增益。
每组保存成员索引、等效参数/复增益、周期展开后的区域中心/跨度、成员数量、单径响应近似误差。
各簇独立生成等效径后相加得到简化信道；不额外做跨簇联合标签拟合。前三种方法拟合复增益，新方法仅相干求和。
LS采用可分离响应内积，不分配巨大“所有天线×子载波×搜索点”矩阵。
原始复数CSI和简化CSI仍按需合成，不保存全量稠密张量。


### 功率加权簇中心径：`power_weighted`

每个簇仍输出K=1条等效径；不改变原有complete-link簇划分，不把fine的`fine-max-paths`改成1。输入为 `params[:,0]=tau`（秒）、`params[:,1]=uy`，以及复数 `gain=beta`；UPA扩展为对uy/uz分别加权。底层raw的第0列为相位（度）、第1列时延（秒）、第2列接收功率dBm、第5/6列为BS端AoD方位/天顶角。`parameters()`取 `uy=sin(theta)*sin(phi)`，`gains()`取 `sqrt(10**((received_power_dbm-tx_power_dbm)/10))*exp(j*phase_deg*pi/180)`。沿用原时延参考和相位，不增加中心频率相位或相对时延处理。

`power_weighted_ray()`计算 `w=abs(gain)**2/sum(abs(gain)**2)`、`q=sum(w[:,None]*params)`、`z=sum(gain)`。与原steering一致：`H[y,k]=sum(beta/sqrt(K)*exp(+j*pi*y*uy)*exp(-j*2*pi*k*B/K*tau))`。没有幅度求和、功率开方，也没有固定中心后的LS二次拟合。全零功率簇的中心无定义，明确报错。

空间中心严格使用物理uy算术均值，不使用AoA平均、圆周平均或周期展开均值；例如uy=+0.99/-0.99等权中心为0。原分组仍使用周期距离，因此边界簇可能近似很差；比较报告单列跨周期边界簇数。真实簇的区域center/width仍按原规则保存，与等效径的位置不是同一概念。单径原样保留；相消使z=0时保留零复增益，已有网络log幅度接口仍按原规则使用数值下限。

误差沿用Gram响应内积：`E + |z|^2*Nant - 2*Re(conj(z)*A(q)^H*Hcluster)`，NMSE除以原簇相干响应能量E。`gain_real/gain_imag`、`params`、`equivalent_error/equivalent_nmse`等字段保持不变；标签缓存哈希含label选项，与旧标签独立。

在仓库根目录运行（City18示例）：

```bash
python multipath/tools/prepare_clusters.py \
  --data-dir multipath/outputs/data/city18_random \
  --array ula --bs-shape 64 1 --n-sc 1024 --n-delay 128 --bandwidth-hz 102400000 \
  --cluster-label power_weighted --model-role all-path --split all

python multipath/tools/train.py \
  --data-dir multipath/outputs/data/city18_random --scene-tag deepmimov3_city18 \
  --array ula --bs-shape 64 1 --n-sc 1024 --n-delay 128 --bandwidth-hz 102400000 \
  --cluster-mode --cluster-route direct --cluster-label power_weighted \
  --model-role all-path --cluster-stage all --stop-after coarse \
  --epochs 50 --batch-size 128 --device cuda:0

python multipath/tools/compare_cluster_labels.py \
  --data-dir multipath/outputs/data/city18_random --scene-tag deepmimov3_city18 \
  --array ula --bs-shape 64 1 --n-sc 1024 --n-delay 128 --bandwidth-hz 102400000 \
  --split test
```

比较工具在完全相同的真实簇上调用现有三种基线和新方法，不训练网络；保存groups.jsonl、metrics.json、run_args.json、run.log和README，目录遵循 `outputs/test/场景/阵列/cluster_label_comparison/时间戳/`。默认前向+20dB目标、全test样本；重构参考是这些目标路径，不是未筛选原始全信道。NMSE越小越好，分别报告全部簇、多径簇和包含簇间交叉项的完整目标信道。Sionna复现只需将data-dir换成`multipath/outputs/data/sionna_munich/paths/20261028_154849`，scene-tag换成`sionna_munich`。本次结果见各场景下cluster_label_comparison的报告，不代表新方法训练后的F1。

多场景入口也支持 `pretrain.py --cluster-label power_weighted`，默认仍为medoid_ls；新标签使用独立method目录。恢复旧运行沿用旧标签，不通过resume切换监督定义。原36配置批处理sh保留旧三方法循环，不自动扩大实验范围。

粗网络不直接预测复数beta：输出位置、置信度、`log(abs(beta)/scale)`，没有相位头。可选 `--fit-complex-gain` 在预测位置固定后联合拟合复数系数，幅度和相位都可能改变，不受网络幅度软约束；关闭时只有网络幅度。此前讨论的“固定网络幅度只求相位”和“幅度软约束拟合”尚无实现。simplify网络的两通道输出是整张复数角时延图，不是逐径复增益头。已运行true_grid15 coarse为method2/direct route + medoid_ls，监督幅度来自真实medoid位置的单簇LS系数；coarse训练验证与阈值扫描默认不做最终复系数拟合。estimated的LOS消除则单独使用单径LS，不能与最终拟合混淆。


标签保存于：

```text
data/场景/paths/原时间戳/clusters/ula或upa/配置hash/
  manifest.json
  labels.jsonl
  prepare_args.json                  # 显式prepare时保存
  analysis_all.json                   # split不同文件名随之改变
```

hash包含数据划分指纹、阵列/带宽/子载波配置、路径筛选、任务角色、聚类阈值与标签方案。
训练自动按需补齐train/val标签；推理只为评价补齐对应split标签。
标签文件可以逐步增加记录，文件存在不表示所有split已经准备完毕。
NLOS角色只对去掉真值LOS后的目标径聚类；estimated和oracle可共用这套目标标签，输入残差不同。
**不同阵列/带宽的簇定义不同，不能直接复用另一配置的标签。**

显式准备示例（也可以省略，让训练自动生成）：

```bash
conda activate lwm_dmv3_env
cd /home/zhizhen/csiyolo
python multipath/tools/prepare_clusters.py \
  --data-dir multipath/outputs/data/sionna_munich/paths/20261028_154849 \
  --array ula --bs-shape 64 1 --bandwidth-hz 102400000 \
  --n-sc 1024 --n-delay 128 --power-threshold-db 20 \
  --cluster-label medoid_ls --cluster-delay-bins 1 --cluster-spatial-bins 1
```

`analysis_*.json`的误差是簇自身复响应误差，不能把“各簇误差和/各簇能量和”当作完整信道NMSE，
因为不同簇之间可能存在相干交叉项。

### 两种路线与阶段

- `--cluster-route direct`：原始实/虚两通道 → 粗检测代表径及区域 → 原始patch → 集合细分。
- `--cluster-route simplify`：先训练2D/3D U-Net预测简化复数张量，再固定它；粗检测输入为“原始两通道＋预测简化两通道”，
  使区域头仍能读取原始展宽信息；之后的patch始终从原始信道（NLOS任务为对应残差）裁剪。

默认`--cluster-stage all`按顺序执行：

```text
simplify（仅方法一）
    → coarse
    → fine_truth
    → fine_predicted（从fine_truth最佳权重初始化）
```

`--epochs`是每个阶段的轮数：方法一100轮意味着4个阶段各100轮，方法二为3个阶段各100轮。
粗网络及简化网络在细分阶段固定；初版不做全流程端到端训练。

旧模式（`--cluster-target true-paths`）粗网络沿用多尺度卷积编码器，每格slot预测存在性、代表径位置/幅度、区域中心相对代表径的偏移和各轴跨度。新等效模式使用前述区域中心头，不输出幅度与额外中心偏移。
代表径与区域中心不是同一个量。粗损失为Focal BCE + 5×位置MSE + 0.2×幅度SmoothL1 + region-weight×区域SmoothL1。
简化网络损失为实/虚两通道MSE，原输入与目标共用消除前完整观测信道RMS；仅评价保留的角时延窗口。

### 原生patch、整数扰动与局部网络

区域边界先向外取整，再每侧扩展`--patch-context-bins`格。
上下文只增加输入，不增加当前目标簇的标签。单径零跨度也会得到非空patch。
空间索引周期环绕，时延越界补零；最多取一个完整空间周期。

`--region-jitter-bins J`为**整数**。仅fine_truth训练时，每个轴独立、等概率采样
`{-J,...,0,...,+J}`，区域整体平移、跨度不变。默认J=1，即`{-1,0,+1}`各1/3。
不移动真实信道或真实路径；按实际裁剪窗口重新计算局部位置标签。由seed、epoch、信道/簇ID决定，重复运行可复现。
验证、测试、fine_predicted默认不加扰动。**没有插值或分辨率加密。**

局部网络：3层不下采样的普通2D/3D卷积 → 带局部坐标和物理格距的token → 2层查询解码器（4个注意力头）→ K条候选。
每个patch单独卷积，token在batch内补齐并用mask处理；因此原始patch尺寸可变。
每候选预测存在概率、相对实际窗口中心的连续偏移、对数幅度。
细分损失为普通BCE + 5×归一化位置MSE + 0.2×对数幅度SmoothL1。
全patch内做一对一匹配，不要求不同径落在不同格子；未匹配候选只计算负样本BCE。
推理只按`fine-conf-thres`筛选，**簇内没有距离NMS**；粗层仍使用可调NMS处理多尺度重复proposal。
第一版不加入可微LS响应训练损失，推理最终联合复系数拟合仍由`--fit-complex-gain`控制。

fine_truth使用真实区域并加整数扰动。fine_predicted提前保存冻结粗网络实际预测的区域及真值对应关系，
有匹配者监督对应组全部成员，无匹配者为背景patch。漏掉的真值组不会产生patch，仍计入完整推理FN。
预测窗口不按真值扩大；漏出窗口的目标仍保留、记入覆盖率和误差，不能默默删除标签。
细分训练跳过成员数超过K的组，并记录数量；粗训练与完整推理评价不删除这些组。
因此若数据含大量超过K的组，应增大K，而不是把训练子集成绩当全量结果。

## 训练与推理用法


### 完整流程命令示例

先运行一条路线，检查标签/训练日志后再扩展正式规模。以下命令不自动执行测试：

```bash
# 方法二，ULA；同一目录包含coarse、fine_truth、fine_predicted
CUDA_VISIBLE_DEVICES=0 python multipath/tools/train.py \
  --cluster-mode --cluster-route direct --cluster-stage all \
  --data-dir multipath/outputs/data/sionna_munich/paths/20261028_154849 \
  --array ula --bs-shape 64 1 --n-sc 1024 --n-delay 128 \
  --cluster-label medoid_ls --cluster-delay-bins 1 --cluster-spatial-bins 1 \
  --patch-context-bins 2 --region-jitter-bins 1 --fine-max-paths 3 \
  --epochs 100 --batch-size 8 --device cuda:0

# 方法一：同一目录额外包含simplify阶段
CUDA_VISIBLE_DEVICES=0 python multipath/tools/train.py \
  --cluster-mode --cluster-route simplify --cluster-stage all \
  --data-dir multipath/outputs/data/sionna_munich/paths/20261028_154849 \
  --array ula --bs-shape 64 1 --n-sc 1024 --n-delay 128 \
  --cluster-label medoid_ls --patch-context-bins 2 --region-jitter-bins 1 \
  --epochs 100 --batch-size 8 --device cuda:0

# 固定完整流程后推理，实际路径替换为训练打印的目录
CUDA_VISIBLE_DEVICES=0 python multipath/tools/infer.py \
  --pipeline-dir multipath/outputs/train/sionna_munich/ula/cluster_param_direct/实际时间戳 \
  --split test --device cuda:0 \
  --conf-thres 0.05 --nms-distance 0.5 --fine-conf-thres 0.5 \
  --fit-complex-gain
```

UPA改为`--array upa --bs-shape 32 32`；DeepMIMO将data-dir改为`multipath/outputs/data/city18_random`。
oracle加`--model-role nlos --los-source oracle`；cancel加`--model-role nlos --los-source estimated --los-checkpoint 已训练LOS模型路径`。
默认先验证direct；不要把未经充分训练的粗模型产生的大量背景区域误认为细分本身无效。

### 训练到coarse停止、coarse独立推理

新增`train.py --stop-after`，只与`--cluster-stage all`组合使用，可选`simplify/coarse/fine_truth/fine_predicted`。
它截取当前路线的训练阶段列表，不会创建后续fine子目录：

```bash
# 方法一：同一时间戳内依次训练simplify与coarse，然后停止
CUDA_VISIBLE_DEVICES=0 python multipath/tools/train.py \
  --cluster-mode --cluster-route simplify --cluster-stage all --stop-after coarse \
  --data-dir multipath/outputs/data/sionna_munich/paths/20261028_154849 \
  --array ula --bs-shape 64 1 --cluster-label medoid_ls \
  --cluster-delay-bins 1 --cluster-spatial-bins 1 \
  --epochs 100 --batch-size 8 --device cuda:0

# coarse独立验证：不需要fine权重，可循环改变conf/NMS选参
CUDA_VISIBLE_DEVICES=0 python multipath/tools/infer.py \
  --pipeline-dir multipath/outputs/train/sionna_munich/ula/cluster_simplify_direct/实际时间戳 \
  --inference-stage coarse --split val \
  --conf-thres 0.10 --nms-distance 0.5 --max-detections 50 \
  --no-fit-complex-gain --device cuda:0
```

方法二改成`--cluster-route direct`，`--stop-after coarse`即只训练coarse。
`--epochs 100`仍表示每个执行阶段100轮，不是两个阶段合计100轮。
不传stop-after时仍运行全部阶段；分多次调用仍创建新时间戳，不支持向原目录原地追加阶段。

infer新增`--inference-stage auto|coarse|fine`，默认auto：
- 指定`--checkpoint .../coarse/best.pt`时自动选coarse；指定fine checkpoint时选fine。
- 指定pipeline-dir时，有fine选fine，仅完成coarse则自动选coarse。
- 完整训练流程也可以显式指定coarse，只加载simplify（若需要）和coarse。
- coarse不使用真值区域输入；`--region-source truth`仅用于fine诊断。

coarse测试目录方法名增加`_coarse`，例如`outputs/test/sionna_munich/ula/cluster_simplify_direct_coarse/时间戳/`。
保存run.log、run_args.json、metrics.json和predictions.jsonl。后者含等效预测、区域、实际裁剪窗口、真值组成员及匹配。
**coarse的P/R/F1评价等效路径组，不是原始逐径性能，不能和fine或旧direct/cancel的逐径F1直接排名。**
NLOS模式的coarse评价仅包含NLOS组，不将外部估计LOS混入组指标。

新增粗选参指标：
- `overall_member_coverage`：匹配区域内的真实成员数/全部目标真实径数；粗漏检组也进入分母。
- `matched_region_member_coverage`：只在成功匹配的区域内统计覆盖率。
- `mean_proposals_per_channel`：每信道的保留粗候选数量。
- `duplicate_proposals`：未匹配预测中，仍处于至少一个等效真值匹配门限内的数量；是重复候选诊断，不是物理重复判定。
- `background_proposals`：其余未匹配候选。

coarse推理若开启`--fit-complex-gain`，固定预测位置，在原始完整输入或对应NLOS残差上拟合复系数，
分别报告`mean_original_clean_csi_nmse`（相对原逐径clean信道）和`mean_equivalent_csi_nmse`（相对等效标签信道）。
两者不能混淆，默认继承infer的最终LS开关；快速阈值扫描建议显式关闭。

### Coarse 验证集参数搜索（GPU0）

```bash
conda activate lwm_dmv3_env
bash /home/zhizhen/csiyolo/multipath/tools/scripts/sweep_cluster_coarse_gpu0.sh ula all
# 检查发现的已完成实验，不执行推理：
bash /home/zhizhen/csiyolo/multipath/tools/scripts/sweep_cluster_coarse_gpu0.sh all all --dry-run
```

脚本调用 `tools/sweep_cluster_coarse.py`，逐个调用 `tools/infer.py`。只搜索已完成 workflow 的 coarse，比较 best/last 两个 checkpoint，confidence=[0.05,0.1,0.2,0.3,0.4,0.5] × NMS=[0.5,0.75,1.0]，每个 workflow 共 36 次完整验证集推理。第二个位置参数可指定 deepmimov3_city18/sionna_munich/all，第一个可指定 ula/upa/all。只使用物理 GPU0，不自动等待尚未完成的训练；重新运行会产生新一轮结果。默认不计算 LS，不访问测试集，不启动细分训练。

每次推理结果保持 `outputs/test/<scene>/<array>/<原方法>_coarse/<时间戳>/` 结构。搜索索引保存在 `outputs/test/<scene>/<array>/cluster_coarse_search/<时间戳>/`：search_args.json 记录本轮训练目录，summary.csv 逐项记录配置和验证结果，selections.json 按每个训练目录给出 best_f1 和 fine_entry，COMPLETE 表示本组搜索完成。fine_entry 要求召回率及总体成员覆盖率均 ≥99%，再最小化每信道候选数，平局选高 F1；无满足配置时为 null，不自动放宽。中途结果仅代表已完成的搜索项。

原始数据按信道记录随机 80/10/10 划分（seed=42）：DeepMIMO 1908/238/239；Sionna 1600/200/200。训练代码分别加载 train 和 val，coarse/best.pt 按验证 loss 保存；搜索继续用 val 选择 checkpoint 和推理参数，最终 test 应在配置固定后单独执行。

### ULA：按最高验证 F1 接续细分训练

`bash multipath/tools/scripts/train_ula_fine_gpu0.sh --epochs 100 --batch-size 32 --fine-max-paths 8 --fine-width 32`

在项目根目录、lwm_dmv3_env 中执行。脚本读取各场景 CLUSTER_COARSE_ALL.csv，每个 ULA 训练目录选择最高验证 F1 的 checkpoint/conf/NMS，共两数据集×两方法×三标签×三 LOS 设置=36组。复制选中的 coarse 和方法一 simplify 权重到新的标准训练时间戳目录，冻结它们，依次训练 fine_truth 和 fine_predicted，各100轮；后者从前者最佳权重初始化。固定 context=2、整数 jitter=1，细分头阈值默认0.5，无细分 NMS。默认只训练和验证；添加 `--test-after` 自动在每组完成后用固定参数测试（包括 LS），不搜索测试集参数。可用 `--dry-run` 预览，不执行训练。重新运行会创建新实验，不自动跳过已完成项。建议正式测试前先验证细分 confidence 是否合适。所有阶段权重位于同一个新训练目录；原始训练目录不变，coarse_selection.json 记录来源及选参依据。


## 参数参考


### 通用入口参数

以下是当前实现，不表示尚未实现的功能已有参数。所有入口另支持`-h/--help`。默认数据路径为本项目绝对路径下的`outputs/data/city18_spatial`；所有入口的`--output-dir`现在是输出根目录，默认outputs；程序在分类/场景/阵列/方法/时间戳下创建本次目录，输出根目录可以已存在。

### 公共数据参数：train.py / stats.py / visualize.py

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--data-dir` | outputs/data/20261026_235430_426466/city18_paths | prepare输出目录 |
| `--array` | ula | ula或upa |
| `--bs-shape NY NZ` | ULA 64 1；UPA 8 8 | y/z阵元数；ULA要求NZ=1 |
| `--bandwidth-hz` | 102400000 | 合成带宽Hz |
| `--n-sc` | 1024 | 子载波数 |
| `--n-delay` | 128 | 从零开始保留的时延格数；网络输入每轴须≥8且能被4整除 |
| `--power-threshold-db` | 20 | 相对前向最强径允许弱多少dB；none/off禁用 |
| `--max-paths` | 0 | 保留径数上限，超过则排除信道；0不限 |
| `--separable-only / --no-separable-only` | false | 是否排除含近邻路径对的信道 |
| `--los-mode` | direct | 历史数据视图参数：direct/oracle/estimated；新训练优先用model-role与los-source；绘图仍用此参数选择模式 |
| `--noise-snr-db` | none | 复AWGN的SNR dB；none/off无噪声 |
| `--sample-num` | -1 | 随机种子固定的样本子集；-1全量；train只控制训练集 |
| `--seed` | 42 | 抽样、噪声及训练随机种子 |
| `--task` | stage1 | 仅接受stage1；没有stage2 |

### prepare.py（不使用上述公共参数）

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--scenario-root` | /home/zhizhen/scenarios | 原始场景根目录 |
| `--scenario NAME [NAME ...]` | city_18_denver | 场景名列表 |
| `--bs ID [ID ...]` | 1 2 3 | BS编号列表 |
| `--shard-size` | 512 | 每个分片的信道记录数量 |
| `--split-mode` | spatial | spatial连续空间区域；random按源信道记录随机划分 |
| `--split-ratios TRAIN VAL TEST` | 0.7 0.15 0.15 | 三个正比例之和须为1；random控制记录数，spatial控制UE位置分位点 |
| `--split-seed` | 42 | random划分种子，与训练seed独立 |
| `--split-gap-m` | 2.5 | spatial边界排除带总宽；0关闭；random忽略并记录有效宽度0 |
| `--output-dir` | outputs/data/20261026_235430_426466/city18_paths | 输出路径分片及索引 |

### train.py额外参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--output-dir` | outputs根目录 | 保存一次训练 |
| `--device` | auto | auto/cpu/cuda:0等 |
| `--epochs` | 50 | 总训练epoch数，resume时也是总数 |
| `--batch-size` | 8 | 每批信道数 |
| `--num-workers` | 0 | DataLoader进程数 |
| `--threads` | 2 | PyTorch CPU线程数 |
| `--hidden-width` | 8 | 基础特征通道数w |
| `--slots` | 2 | 每尺度每格候选容量 |
| `--enable-amp-pred / --no-enable-amp-pred` | true | 是否训练网络log幅度头；不影响推理LS开关 |
| `--lr` | 0.001 | AdamW学习率 |
| `--weight-decay` | 0.0001 | AdamW权重衰减 |
| `--val-sample-num` | -1 | 验证子集大小；-1全量 |
| `--resume` | 空 | checkpoint路径；恢复模型/优化器等，写入新输出目录 |

### infer.py（参数独立，不接受公共数据参数）

| 参数 | 默认值 | 含义 |
|---|---|---|
| `--checkpoint` | 必填 | 模型权重及数据/物理配置 |
| `--output-dir` | outputs根目录 | 输出推理结果 |
| `--data-dir` | 空 | 可替换数据所在路径，但索引指纹须与训练一致；当前不支持直接换新场景 |
| `--split` | test | train/val/test |
| `--sample-num` | -1 | 推理子集大小 |
| `--batch-size` | 4 | 推理批大小 |
| `--device` | auto | auto/cpu/cuda:0等 |
| `--threads` | 2 | CPU线程数 |
| `--conf-thres` | 0.05 | 检测置信阈值；AP也受此截断 |
| `--nms-distance` | 0.5 | 以原生格点为单位的欧氏距离去重阈值，空间轴周期；0关闭 |
| `--max-detections` | 50 | 每信道最多输出路径数 |
| `--delay-tol-ns` | 10 | 评价时延误差容限，不改变模型输出 |
| `--spatial-tol-bins` | 1 | 评价各空间轴容限，不改变模型输出 |
| `--fit-complex-gain / --no-fit-complex-gain` | true | 是否附加复增益LS、重建NMSE及拟合幅度指标 |
| `--los-mode` | checkpoint内设置 | 历史direct/oracle参数；新消除推理用los-source覆盖来源 |
| `--noise-snr-db` | checkpoint | 沿用训练值，或传数字/none/off覆盖 |

### stats.py / visualize.py / compare_los.py / validate.py

| 入口 | 参数 | 默认值与含义 |
|---|---|---|
| stats | `--split` | all；all/train/val/test，all仍排除gap |
| stats | `--output-dir` | 必填；统计结果目录 |
| visualize | `--split` | all；同上 |
| visualize | `--plot-num` | 8；自动类别选样的最多数量，可能不足；最多8类别 |
| visualize | `--sample-indices I [I ...]` | 不指定；指定当前筛选/抽样视图中的零起始下标，优先于自动选样和plot-num |
| visualize | `--predictions-file` | 空；提供infer的predictions.jsonl则按来源ID叠加已有预测 |
| visualize | `--plot-dpi` | 150；PNG分辨率 |
| visualize | `--output-dir` | 必填；图集目录 |
| compare_los | `--direct-dir` | 必填；direct推理目录 |
| compare_los | `--oracle-dir` | 必填；oracle推理目录 |
| compare_los | `--output-dir` | 必填；配对比较目录 |
| validate | `--verbosity` | 2；可取0/1/2，控制测试输出详细程度；无结果目录 |

### 簇流程参数

| 参数 | 默认 | 作用 |
|---|---|---|
| `--cluster-mode` | train关闭；infer自动识别 | 开启新流程 |
| `--cluster-label` | medoid_ls | strongest_ls / medoid_ls / virtual_ls |
| `--cluster-delay-bins` | 1.0 | 簇内任意两径的最大时延距离，严格小于 |
| `--cluster-spatial-bins` | 1.0 | 每个空间轴的最大周期格点距离，严格小于 |
| `--cluster-label-dir` | 数据目录下配置hash | 使用显式准备的标签目录 |
| `--cluster-route` | direct | direct / simplify |
| `--cluster-stage` | all | all / simplify / coarse / fine |
| `--simplify-checkpoint` | 空 | 单独训练后续阶段时导入简化权重 |
| `--coarse-checkpoint` | 空 | 单独训练fine时导入粗权重 |
| `--region-source` | train=truth；infer=predicted | 单独fine阶段的区域来源；all会顺序执行两种来源 |
| `--patch-context-bins` | 2 | 每侧增加原生格点数量 |
| `--region-jitter-bins` | 1 | 真值区域训练的整数平移半径；0关闭 |
| `--fine-max-paths` | 3 | 每簇候选容量；训练超容量组不截断，跳过并报告 |
| `--fine-width` | 32 | 细分特征宽度，须为4的倍数 |
| `--fine-conf-thres` | train=0.5；infer继承 | 簇内候选存在概率门限 |
| `--region-loss-weight` | 1.0 | 粗区域损失权重 |
| `--coarse-conf-thres` | 0.05 | 训练时提取预测区域/验证的粗门限 |
| `--coarse-nms-distance` | 0.5 | 训练时粗候选NMS距离 |
| `--coarse-max-detections` | 50 | 训练时每信道最多粗区域 |
| infer的`--conf-thres / --nms-distance / --max-detections` | 0.05 / 0.5 / 50 | 推理时覆盖粗候选策略；细分阈值单独设置 |
| `--pipeline-dir`（infer） | 空 | 一次训练流程根目录，读取workflow.json |

原有`--epochs / --batch-size / --hidden-width / --slots / --lr / --weight-decay / --sample-num / --val-sample-num / --seed`继续有效。
簇训练当前使用`--num-workers 0`，幅度头固定开启；独立LOS检测仍走原有非簇流程。
簇推理当前逐信道、逐区域处理，`infer.py --batch-size`保留为兼容参数，不改变簇推理分批方式。
完整推理默认使用预测区域；`--region-source truth`仅作诊断，结果方法名自动加`_truth_region`，不可混作部署成绩。
`--init-checkpoint`在簇模式用于fine权重初始化；`--resume`仅用于显式指定的单阶段，不能与all混用。

## 输出与结果阅读


### 一次流程一个时间戳目录

```text
outputs/train/场景/ula或upa/cluster_simplify_direct/时间戳/
  run.log
  run_args.json
  workflow.json
  simplify/       run_args.json, run.log, history.jsonl, best.pt, last.pt
  coarse/         run_args.json, run.log, history.jsonl, best.pt, last.pt, val_metrics_last.json
  fine_truth/     run_args.json, run.log, history.jsonl, best.pt, last.pt, region_summary.json, val_metrics_last.json
  fine_predicted/ 同上
  proposals/      fine_truth_train_regions.jsonl, fine_predicted_train_regions.jsonl, 对应val文件
```

方法二方法名为`cluster_param_direct`，没有simplify阶段。输入为oracle/cancel时最后一段变为oracle/cancel。
只有根目录有时间戳。导入的上游阶段权重复制到本次根目录相应子目录，workflow使用相对路径；共享数据标签不重复复制。
外部冻结LOS模型是已有基线，不在此流程重新训练，路径写入run_args。
simplify/coarse/fine_truth以val loss选best；fine_predicted以完整val流程的合并全路径F1选best。
F1并列保留较早轮次。每轮fine_predicted的完整验证包括粗漏检，不只评价成功提出的区域。

训练日志记录损失分量、粗簇F1、区域成员覆盖率、patch大小、真值区域细分F1和预测区域全流程F1。
`region_summary.json`保存超容量组、粗漏检组和背景区域计数。随机扰动只在训练开启。
测试保存`run.log/run_args.json/metrics.json/predictions.jsonl`，不自动为所有样本画图。
metrics包含原有逐径分组、合并全路径指标、粗簇指标、近邻对两径同时匹配比例、区域覆盖率和可选LS NMSE。
覆盖率目前以已匹配的粗区域成员为分母，必须与粗召回和最终FN一起看，不能当全信道召回。
预测JSON包含每条细分径所属粗簇ID、区域和实际窗口；cancel另外保存合并LOS后的最终路径。

## outputs各目录与输出控制

以下表格中的旧目录名用于识别实验；已全部迁移，实际位置见[输出目录索引](outputs/OUTPUTS_INDEX.md)。新目录采用分类/场景/阵列/方法/时间戳，不再由output-dir直接指定末级目录。

| 当前目录 | 内容/用途 |
|---|---|
| city18_paths | 5个paths_XXXXX.npz分片（raw+offsets）、index.jsonl逐信道索引、manifest.json统计/字段/划分信息、prepare_args.json |
| ula_stats | stats.json（默认20dB视图统计）及run_args.json |
| ula_smoke、upa_smoke | direct小规模训练：run_args、data_summary、history.jsonl、best.pt、last.pt |
| ula_oracle_smoke、upa_oracle_smoke | oracle小规模训练；文件类型同上 |
| ula_eval、upa_eval | 当前direct推理结果：run_args.json、predictions.jsonl、metrics.json |
| ula_oracle_eval、upa_oracle_eval | 当前oracle推理结果；文件类型同上 |
| ula_los_comparison、upa_los_comparison | comparison.json；检查样本/条件一致后汇总direct/oracle分组对照 |
| ula_gallery_full | 当前ULA全前向路径、8类样本图集 |
| upa_gallery | 当前UPA全前向路径、8类样本图集；未带full后缀但同样关闭20dB筛选 |
| ula_prediction_gallery、upa_prediction_gallery | test子集中各3例，默认20dB，叠加对应direct预测及LS重建残差 |
| ula_infer、upa_infer | 开发早期推理；随后增加周期/未折叠空间误差和统一强弱径参考，已被*_eval替代，请不要混用 |
| ula_gallery | 开发早期ULA六例图集，分类和坐标显示经过后续修订；请优先看ula_gallery_full |

`predictions.jsonl`逐信道保存来源、元数据、真值参数/复增益、预测位置/置信度/log幅度、一对一匹配；启用LS时额外保存拟合复增益、条件数、重建误差。`metrics.json`包含总体及分组指标、PR曲线数据和可选LS幅度指标，不另建PR文件。没有保存逐样本完整CSI或全部中间特征。新增cancel推理还保存消除前LOS估计、合并路径列表和可选最终联合复增益，见LOS流程说明。

输出控制边界：

- 只需要统计就运行stats；只训练运行train；只推理运行infer；不运行visualize就不生成图。训练不会自动调用推理、绘图或第二阶段。
- `--output-dir`控制保存根目录，`--scene-tag`、`--method`与`--run-id`控制实验目录，`--sample-num`控制处理样本量，`--plot-num`/`--sample-indices`控制绘图样本，`--plot-dpi`控制PNG清晰度。
- infer的`--no-fit-complex-gain`关闭拟合相关计算/字段，但基础预测和指标仍保存。
- 当前没有`--save-png`、`--save-pdf`、`--save-predictions`、`--save-last`等逐文件开关；绘图会固定保存PNG/PDF/CSV/JSON/HTML。visualize有预测时优先使用已保存的拟合系数，否则自行做LS重建；因此infer关闭LS并不禁止后续绘图LS。
- 每个实验以run_args.json为实际配置依据；目录名本身不决定参数。新实验使用output-dir指定根目录，scene-tag指定场景，method指定方法，run-id指定秒级时间戳；建议直接用run_city18.py组织依赖。

例：仅做已有模型推理、不拟合增益、不绘图：

（当前可执行命令统一见文首“运行命令”。）

## 图集命名、文件与子图

`index.html`是整个图集入口；`samples.json`记录展示标签、当前视图下标和真实来源ID；`run_args.json`记录筛选条件。文件前缀`00_single_LOS`中的00是图集内顺序，不是UE编号；真实ID如`city_18_denver/bs1/channels/ue61`见图标题/JSON。自动选样不重复，一例可符合多个类别但只展示一次，因此类别可能缺失，`--plot-num`不是强制补足数量。

| 类别名 | 选样规则 |
|---|---|
| single_LOS / single_NLOS | 筛选后仅1径，按其LOS标记分类 |
| separated_multipath | 2–3径，没有所有轴均小于1格的路径对 |
| strong_LOS_weak_NLOS | 同时含LOS/NLOS，最强LOS幅度≥最强NLOS幅度的3倍，约9.54dB |
| close_delay_far_angle | 至少一对路径时延差<1格，至少一空间轴差≥1格 |
| far_delay_close_angle | 至少一对路径时延差≥1格，各空间轴差<1格 |
| close_delay_close_angle | 至少一对路径所有轴差均<1格 |
| complex_multipath | ≥5径，选择未展示候选中径数最多的一例；不是已证明的物理散射簇 |
| selected | 通过sample-indices手动选样；不自动命名类别 |

这里angle指方向余弦网格距离，不是固定角度数；空间距离按FFT周期计算。分类依据消除前视图，oracle绘图仍保留完整direct/oracle对照。

每例文件：主图`.png`和`.pdf`内容相同；`_complex.png`显示实部/虚部；UPA额外`_slices.png`；有对应预测时额外`_reconstruction.png`；`_paths.csv`为消除前所选路径参数表，`.json`为元数据、物理配置、参数和归一化尺度。CSV的gain/power是信道功率增益（不是接收dBm），不是全部原始路径。

**ULA主图2×3子图**：

- 上左：direct时延–uy幅度图；上中：oracle残差，沿用direct峰值作色标参考；上右：oracle残差用自己的峰值独立归一化，因此可看结构但不能和左图直接比较绝对强度。
- 下左：各路径增益随绝对时延的分布，橙LOS/蓝NLOS，`20log10|g|=10log10|g|²`。
- 下中：第一个阵元的子载波频率响应幅值（横轴频偏，不是3.5GHz绝对频率）。
- 下右：BS/UE的xy位置，只显示端点，不是散射点地图。

**UPA主图2×3子图**：上排direct、下排oracle；每排依次为沿uz取最大得到时延–uy、沿uy取最大得到时延–uz、沿时延取最大得到uz–uy。六张图共享direct峰值参考。最大投影不是功率求和，可能掩盖重叠结构。

**UPA切片**：取最强路径所处格子的整数下标，分别固定uz、固定uy、固定时延，显示direct数据的真实切面；横纵轴是格点下标，标题标出固定下标。它们不是上面最大投影的重复图。

**complex图**：左实部右虚部，均除以direct角时延域最大幅值便于显示；ULA显示完整平面，UPA取沿uz积分能量最大的平面。这个显示尺度不等于训练用的CSI RMS归一化尺度，而且展示的是direct信号，即使当前los-mode为oracle也一样。

**reconstruction图**：左当前模式的观测、中预测参数加LS系数重建、右观测减重建；UPA沿uz取幅值最大投影。含噪声时右图包含噪声，不等同于metrics中以无噪信道为参照的NMSE。

主图真值空心圈：青色LOS、绿色NLOS；白叉是从predictions文件读取的同一组预测。当前实现会把同一组白叉叠到direct/oracle面板，它们**不是两个模型各自的预测**，也不代表在每个面板重新推理。预测来源必须看run_args；早期ula/upa_prediction_gallery使用direct模型，迁移后的ula_estimated_gallery使用estimated残差的NLOS模型。背景图通常显示[-60,0]dB，低于范围会饱和为最低颜色；看不到高亮不代表真值路径不存在。

## 结果索引

- [DeepMIMO 簇实验](outputs/test/deepmimov3_city18/CLUSTER_RESULTS.md)
- [Sionna 簇实验](outputs/test/sionna_munich/CLUSTER_RESULTS.md)

fine_predicted/best.pt 按完整级联验证 F1 保存；val_metrics_last.json 仅对应最后一轮，不能当作 best 的指标。NLOS 模式 pipeline_f1 合并单独 LOS，groups/all 则只评价 NLOS。coarse 指标评价等效簇，fine 指标评价原始路径，二者不能直接比较数值。

### 细分阈值验证搜索：部署时使用估计 LOS 消除

```bash
conda activate lwm_dmv3_env
bash /home/zhizhen/csiyolo/multipath/tools/scripts/sweep_ula_fine_gpu0.sh
```

固定每组 fine_predicted/best.pt、coarse checkpoint 和已选 coarse 阈值/NMS，扫描细分阈值 0.05/0.1/0.2/0.3/0.4/0.5/0.6/0.7/0.8。所有 NLOS 组（含 oracle 训练组）推理时显式改为 estimated LOS 消除，整个 simplify/coarse/fine 链条均以估计残差运行；all-path 组仍用完整信道。保留训练与推理 LOS 来源字段，oracle→estimated 是分布迁移评价，不重训网络、不重新选 checkpoint。仍假设已知 LOS 是否存在，不包含 LOS/NLOS 分类器。

只使用 val，关闭 LS；best.json 按完整路径 full_f1 选择细分阈值，同时 summary.csv 保留 primary（NLOS组只含NLOS）及 full 指标。汇总位于 outputs/test/<scene>/ula/fine_estimated_search/<时间戳>/，每项推理在独立方法/时间戳目录。可用 --dry-run 检查数量，--scene 指定数据集，--thresholds 覆盖阈值列表。重新运行不自动续跑。

### 输入路径与检测目标独立配置

DeepMIMO准备阶段可用 `tools/prepare.py --path-sector all` 保存所有非空信道（包含仅后向路径的信道）。旧数据没有保存这些信道，训练时开关不能恢复它们。训练公共数据接口新增：

```bash
--path-sector all --input-power-threshold-db none --target-power-threshold-db 20
```

含义：全方向、所有路径参与CSI合成，仅将相对所选方向范围内最强径不低于20 dB的路径作为目标。功率参考在LOS消除之前确定。输入和标签阈值省略时继承旧 `--power-threshold-db`，方向默认front，旧checkpoint仍使用旧行为。目标必须属于输入路径范围；常规train入口默认delay-window-policy=input；预训练入口默认target，仅检查目标径。噪声和RMS以完整输入信道计算。clean/full_clean重建参考也包含弱背景，不仅是检测目标。标签缓存包含新配置。推理从checkpoint继承，不静默改变数据视图。

基线和fine推理增加 weak_path_diagnostics：先做主目标一对一匹配，剩余预测匹配非目标输入径；记录weak_truth、weak_matched、duplicate_predictions和unexplained_predictions。主指标仍严格将非目标预测计为FP，辅助指标解释其中真实弱径检出、邻近重复与无真实对应的候选；该匹配基于既定容差，不是物理可分辨性证明。coarse仍只评价等效目标簇，不把原始弱径与等效簇直接混合匹配。

当前损失仍只监督目标径，弱径未作为正标签；这是强目标检测实验，不等于弱径监督学习。全方向ULA/UPA只解释可观测方向余弦，前后镜像的完整角度不可辨识；已有physical direction指标采用前向代表，不应解释为全空间真实角度误差。

### 时延窗口筛选与弱径背景

预训练默认 `--delay-window-policy target`，仅20dB目标径超出128格时排除整个信道；`input`可复现此前任意输入径超窗即排除的规则。独立evaluate-run恢复原训练规则，旧运行没有该字段时使用input。功率门限基准仍是消除前全方向最强径。数据摘要额外记录保留的超窗弱径数、涉及信道数以及超过10微秒OFDM周期的路径数。

全部弱径参与完整CSI合成，归一化和完整CSI NMSE也包含它们。辅助指标weak_truth/weak_matched只统计窗口内弱径，weak_outside_window单独报告窗口外数量。窗口外原始时延不作为可检出目标；非整数格点路径仍可能在窗口内产生泄漏。若弱径超过完整OFDM周期，合成保留其原始时延的频域指数（采样频率上自然产生时延周期歧义），不截掉或手动折叠其物理标签；这不是显式时域ISI/ICI仿真。

LOS训练仍监督真实LOS，不因弱NLOS超窗排除样本；若LOS本身超窗，则不纳入LOS定位训练。不能从窗口内唯一恢复窗口外LOS。新旧准备数据身份可能不同，因此不能用新筛选数据静默加载旧数据指纹权重。


## 服务器 B 新模式 all-path 级联阈值扫描

在仓库根目录运行 `bash multipath/tools/scripts/sweep_moment_server_b.sh direct 0` 或 `bash multipath/tools/scripts/sweep_moment_server_b.sh simplify 3`。第二个参数是物理 GPU。默认加载 20261209_202122 的 fine_truth/best.pt，后续可以追加 `--fine-stage fine_predicted`。脚本不创建 tmux。两条路线各自读取 coarse_selection.json，均按预测区域裁剪。simplify 使用同一预测简化图供 coarse 和 fine 使用。验证集、阈值、临时数据与目录规则同下节。

新模式的 F1 匹配等效径标签。网络复增益对应 summary.csv 中 full_csi_nmse，联合 LS 对应 fitted_full_csi_nmse，两者均与完整原始干净 CSI 比较。best.json 分列 best_full_f1、best_full_nmse 和 best_fitted_full_nmse。与下节旧模式的 LS 列含义不同。

## 旧模式 fine 级联阈值扫描

默认使用 fine_truth。estimated 的 fine_predicted 扫描运行 `bash multipath/tools/scripts/sweep_pretrain_fine_truth_gpu1.sh --fine-stage fine_predicted`，权重和输出目录随阶段切换为 fine_predicted。原临时数据已清理时，自动寻找同索引的预训练数据，找不到则按原配置临时重建并核对索引。

`tools/sweep_pretrain_fine_truth.py --run 原预训练目录` 在**验证集**固定 `coarse/best.pt`、`coarse_selection.json` 中的置信度和 NMS，以及 `fine_truth/best.pt`，扫描 fine 置信度。区域来自 coarse 实际预测，不使用真实簇区域。estimated 路线沿用该运行的 LOS 网络估计消除，最终另报告合并 LOS 的全路径指标。不会加载正在训练的 fine_predicted。

两项现有15场景实验可分别启动：

```bash
bash multipath/tools/scripts/sweep_pretrain_fine_truth_gpu0.sh
bash multipath/tools/scripts/sweep_pretrain_fine_truth_gpu1.sh
```

默认全部验证信道，阈值为 `0.01 0.03 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.6 0.7 0.8`。可在 shell 命令末尾覆盖 `--thresholds ...`、`--sample-num 2000`（抽样检查）、`--progress-every 1000`、`--no-fit-complex-gain`。两个脚本固定物理 GPU0/1，内部均使用 `cuda:0`；不会创建 tmux，也不会中止现有训练。

每个信道只执行一次 coarse/fine 前向，保留最低阈值候选后分别筛选，没有新增 fine NMS。默认各阈值都做联合复增益 LS，记录完整原始 CSI 的 NMSE。`primary_*` 为检测任务指标（estimated 为 NLOS）；`full_*` 为加回估计 LOS 后的全路径指标。幅度误差默认来自网络输出，LS 后幅度误差另见 `fitted_amplitude_metrics`。误差只统计匹配成功的路径。为限制全量多阈值扫描的内存，使用累计统计，不保存逐路径预测、AP 和 PR 曲线。

结果位于 `原运行/fine_truth/cascade_sweep/YYYYMMDD_HHMMSS/`：`run_args.json`、`run.log`、`status.json`、权重快照 `checkpoints/`、每阈值 `thr*/metrics.json`、总表 `summary.csv/json`，全部完成后生成 `best.json`，分别列出最佳全路径 F1、任务 F1 和完整 CSI NMSE。扫描中每1000个信道保存部分结果（`complete=false`）；不覆盖训练文件，不更改 fine_predicted 使用的参数。选择阈值后仍需独立测试集评价。

扫描会在数据运行临时目录的同级建立 `fine_truth_sweep_*`，硬链接原始只读路径文件，并复制小型 LOS 缓存，避免原训练结束清理数据影响扫描。扫描正常结束、普通异常或 SIGINT/SIGTERM 时清理自身缓存；SIGKILL 无法执行清理。不要在扫描尚未建立缓存前删除源数据。
