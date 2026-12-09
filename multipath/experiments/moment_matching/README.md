# 一阶三径 / 二阶六径复矩匹配

这是独立离线实验，不训练网络，不修改已有簇定义、基线或训练入口。`run.py`读取现有路径分片，不创建训练缓存。全部已存储路径参与分簇，不删除后向、弱径，不限制128时延窗。源数据在生成时已排除的信道无法由本程序恢复。

## 运行

在csiyolo根目录，使用已有lwm_dmv3_env：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python multipath/experiments/moment_matching/run.py \
  --data-dir /实际路径/paths \
  --output-dir multipath/outputs/test/场景/ula/moment_matching \
  --per-scene 1000 --max-channels-per-scene 20 --seed 42
```

`--per-scene 0`遍历所有已有信道；否则先在每个场景用固定种子的reservoir抽样。按分片顺序处理，达到各场景复杂信道配额后停止；不是总体无偏估计。`--min-cluster-paths 4`默认选择至少有一个L>3簇的信道；六径主实验设置为7，对该信道所有簇评测并合成完整CSI。默认参数64天线、1024子载波、102.4MHz，分簇两个轴阈值均1原生格点。`--exhaustive-limit 2000`控制候选组合穷举上限，超出后用QR、max-volume和`--random-starts 5`个随机起点做1-swap，不执行2-swap。

## 方法与数值约定

`run.py`的`compress`是独立多径接口，输入物理参数数组[tau_s,uy]与复增益、ChannelConfig、阶数，返回各策略的选中索引、复增益和诊断。复矩为[1,x,y]或[1,x,y,x²,xy,y²]的复增益加权和。沿用labels中的medoid周围周期展开和包围盒中心；分别归一化x/y。半波长ULA的空间指数为+jπnuy，延迟指数为−j2πkB/Nf tau，增益归一化1/sqrt(Nf)。不重新设置中心频率或相位。

A为QR列主元；B最大化log奇异值乘积（满秩时即log绝对行列式），QR初始化局部换列；C以完整空间频率CSI的NMSE选基。A/B/C均只解矩方程求增益，没有信道LS。秩小于行数时，lstsq只作用于矩方程，不是CSI拟合。阈值1e-12倍全矩阵最大奇异值；逐行后向误差必须小于1e-9。近退化情况下属于数值精度内的匹配，不宣称符号精确。

搜索使用现有完整CSI Gram矩阵；最终指标显式用complex128计算全部64×1024响应。`gram_dense_difference`核验两者。K1基线直接调用原来的virtual_ls、medoid_ls、strongest_ls，保留其原增益LS定义。

## 输出

每次创建output-dir/YYYYMMDD_HHMMSS，含配置、逐簇JSONL/CSV、逐信道JSONL、统计JSON、图及report.md。CSV中的复增益、位置等数组保存为字段；JSONL保留结构。统计区分全部簇、实际压缩簇、满秩实际压缩簇。信道NMSE由各簇等效响应相加后计算，包含跨簇交叉项。弱径不被移除。

`analyze.py`补充配对比较、基线逐簇结果和解释；主入口自动调用。`plots.py`输出NMSE分布、条件数/增益放大/理论界关系、最佳/中间/最差典型簇。`test_moments.py`检查满秩矩匹配、退化降秩、无压缩恒等重构及穷举优于初始基。

```bash
python multipath/experiments/moment_matching/test_moments.py
```

理论界前因子sqrt(Nt)/(P+1)!；Q=2πmax|f*x−n*y/2|。归一化界应与sqrt(NMSE)比较。时延空间范围小并不自动保证Q小，当前未居中的天线/频率索引必须保持一致。
