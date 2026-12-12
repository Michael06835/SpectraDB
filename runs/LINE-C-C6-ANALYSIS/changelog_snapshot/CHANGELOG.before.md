# CHANGELOG

## 2026-06-13
### 完成内容
* 初始化SpectraDB项目目录
* 配置Python环境
* 配置Conda环境
* 创建`spectra-db`虚拟环境
* 安装RDKit
* 完成开发环境测试
### 当前进度
* 项目框架已建立
* 数据库设计方案已确定
### 下一步计划
* 测试`compound_master.csv`分子信息文档能否建立
* 获取2000–5000个有机小分子基础信息以进行测试
* 编写与测试数据库构建程序
* 完成`Master Database`数据库第一版构建

## 2026-06-18
### 完成内容
* 编写与测试`Master Database`第一版构建程序
* 完成基于PubChem API的顺序取样数据库构建流程验证
* 测试100、5000、50000、100000条顺序取样数据库的生成
* 验证RDKit分子标准化流程
* 验证分子结构标识符及分子量等属性可以自动生成
* 完成数据库质量检测流程设计与测试并确定清洗策略
* 针对顺序取样的CID偏倚性问题设计分层随机取样数据库构建方案并编写代码
### 当前进度
* `Master Database`构建流程已验证可行
* 顺序取样流程已通过验证
* 分层随机取样流程等待验证
* 已确定数据清洗规则为删除同位素与多组分记录
### 下一步计划
* 完成100000条分层随机取样数据库生成并建立`compound_master_100000_random.csv`
* 完成正式数据清洗
* 收集光谱数据

## 2026-06-19
### 完成内容
* 对分层取样流程进行验证
* 添加检查点模块
### 当前进度
* 发现程序容易因为无法kekulize分子而崩溃，添加try...except...模块与检查点模块
* 正在运行分层随机取样代码
### 下一步计划
* 完成100000条分层随机取样数据库生成并建立`compound_master_100000_random.csv`
* 完成正式数据清洗
* 收集光谱数据

## 2026-06-20
### 完成内容
* 完成分层取样流程验证
* 生成索引数据库
* 完成数据库清洗
### 当前进度
* 索引数据库已搭建
* 数据已清洗
### 下一步计划
* 根据索引数据库收集单光谱数据

## 2026-07-01
### 完成内容
* 编写NIST光谱下载器
* 编写SDBS光谱下载器
* 以十万个随机取样分子为索引从下载光谱
### 当前进度
* 正在下载NIST上可获取光谱
### 下一步计划
* 从SDBS等渠道继续下载光谱

## 2026-07-02
### 完成内容
* 重写`scripts/harvest_nist.py`最小可靠版，修复真实JCAMP-DX下载链路
* 完成NIST前10个顺序样本测试，保存的`.jdx`均含真实JCAMP-DX标记
* 完成20个样本稳定性测试
* 更新`AGENTS.md`，明确Phase 1策略与数据真实性规则
### 当前进度
* NIST真实JCAMP-DX下载链路已打通
* 旧测试产物已归档到`archive/2026-07-02/`
### 下一步计划
* 运行100、1000个顺序样本测试

## 2026-07-03
### 完成内容
* 完成NIST 100个顺序样本测试
* 完成NIST 1000个顺序样本稳定性测试
* 更新`TODO.md`
### 当前进度
* NIST小样本测试全部通过
### 下一步计划
* 进行NIST全量采集

## 2026-07-14
### 完成内容
* 完成NIST Round 1全量采集
* 处理master化合物86295个，覆盖唯一CID 6534个（覆盖率7.57%）
* 保存真实光谱7340条：IR 6154、UV-Vis 1186、Raman 0
* 生成`raw/nist/nist_metadata.csv`（7340行）
### 当前进度
* NIST实验IR、UV-Vis数据就绪；NIST无Raman数据
### 下一步计划
* 归档Round 1产物
* 评估其他Raman数据源

## 2026-07-28
### 完成内容
* 归档NIST Round 1与旧测试产物到`archive/`
* 更新Git忽略规则，收敛仓库
* 导出环境锁定文件（`environment.yml`、`explicit-win-64.txt`、`requirements-pip-exact.txt`）
### 当前进度
* 仓库状态收敛，Phase 1采集基建完成
### 下一步计划
* 建立QM9S计算光谱训练数据

## 2026-07-30
### 完成内容
* 下载QM9S数据集（`qm9s.pt`及IR、Raman、UV-Vis计算光谱CSV）
* 下载GDB-9-Ex数据集（`gdb9_ex.csv`）
* 下载实验Raman数据（`raman_spectra_api_compounds.csv`等）
* 检查QM9S数据文件结构
### 当前进度
* 训练数据源就绪
### 下一步计划
* 构建QM9S manifest

## 2026-07-31
### 完成内容
* 编写并运行`scripts/build_qm9s_manifest.py`
* 生成QM9S manifest（129817个样本，无缺失SMILES、无重复编号）
* 验证IR、Raman、UV-Vis三个光谱CSV行数与manifest一致
### 当前进度
* QM9S索引表建立
### 下一步计划
* 将光谱CSV转换为NPY矩阵

## 2026-08-01
### 完成内容
* 编写并运行`scripts/prepare_qm9s_dataset.py`
* IR、Raman转为float32 NPY（129817×3501，500–4000 cm⁻¹）
* UV-Vis转为float32 NPY（129817×701，1–15 eV）
* 完成光谱质量检查（0非有限值、2条全零UV-Vis、129条强度离群）
* 生成Bemis–Murcko scaffold split（80/10/10，28501个scaffold，跨分区零重叠）
### 当前进度
* QM9S光谱矩阵与数据划分就绪
### 下一步计划
* 生成模态有效性mask

## 2026-08-02
### 完成内容
* 编写并运行`scripts/build_qm9s_valid_splits.py`
* 生成模态有效性mask，三模态完整配对129815个样本
* 编写并运行`scripts/build_qm9s_morgan_fingerprints.py`
* 生成Morgan指纹（radius=2，2048bit，全部有效）
* 修复RDKit环境，保留修复前后环境快照
### 当前进度
* 多模态配对数据就绪
### 下一步计划
* 建立分子结构库

## 2026-08-09
### 完成内容
* 编写并运行`scripts/qm9s_structure_tools.py`
* 建立QM9S结构库（129817个有效结构）
* 生成原子、键、官能团、环、共轭体系标注
* 提供结构渲染命令（带编号与官能团高亮）
### 当前进度
* 结构标注数据就绪
### 下一步计划
* 生成官能团多标签矩阵

## 2026-08-13
### 完成内容
* 编写并运行`scripts/prepare_functional_group_labels.py`
* 生成官能团多标签矩阵（129817×14）
### 当前进度
* IR基线训练标签就绪
### 下一步计划
* 训练IR 1D-CNN基线

## 2026-08-14
### 完成内容
* 编写IR 1D-CNN训练管线（Residual 1D-CNN encoder + 14标签头）
* 完成sanity测试与正式训练（seed 42/123/2026）
* 完成类别不平衡消融实验（sqrt pos_weight不采用）
* 完成阈值校准实验（保留统一阈值0.5）
* 汇总三随机种子结果
### 当前进度
* IR-v1冻结：test Micro-F1 0.9406±0.0048、mAP 0.9689±0.0050、Macro-AUROC 0.9954±0.0007
### 下一步计划
* 提交基线并冻结IR-v1

## 2026-08-15
### 完成内容
* 提交QM9S IR 1D-CNN基线v1（commit 9e4b743）
* 更新`.gitignore`（忽略raw/、processed/、模型checkpoint、master CSV等大型生成文件）
* 更新环境锁定文件
* 更新`README.md`、`CHANGELOG.md`
* 编写Raman 1D-CNN训练管线（复用IR管线模式）
* 完成sanity测试与正式训练（seed 42/123/2026）
* 完成类别不平衡消融实验（sqrt pos_weight不采用）
* 完成阈值校准实验（保留统一阈值0.5）
* 汇总三随机种子结果并冻结Raman-v1
### 当前进度
* IR单模态基线完成并冻结
* Raman-v1冻结：test Micro-F1 0.9151±0.0014、mAP 0.9548±0.0044、Macro-AUROC 0.9911±0.0004
### 下一步计划
* UV-Vis 1D-CNN单模态基线
* IR、Raman、UV-Vis模态对比分析
* IR、Raman、UV-Vis三模态融合
* 完整分子结构候选推断与可视化
* 实验域数据（NIST、API-Raman）验证与微调
* 开放集识别与可解释性分析

## 2026-08-16
### 完成内容
* 编写UV-Vis 1D-CNN训练管线（复用IR/Raman管线模式）
* 完成sanity测试与正式训练（seed 42/123/2026）
* 完成类别不平衡消融实验（sqrt pos_weight不采用）
* 完成阈值校准实验（canonical阈值保留0.5，校准结果作为辅助）
* 完成BatchNorm重校准诊断（非低mAP主因）
* 汇总三随机种子结果并冻结UVVIS-v1
* 弃用GDB-9-Ex为主训练数据，降级为备用外部域/方法迁移数据集
* 新增`task/`（任务说明书）与`competitor/`（文献竞争态势周检）目录
### 当前进度
* IR、Raman、UV-Vis三个单模态基线全部完成并冻结
* UV-Vis在共享14类标签上明显弱于振动光谱（当时 test Micro-F1 0.4892±0.0406），定位为研究问题observation
* 当前进入UV专属共轭/发色团化学语义标签设计（Line A）
### 下一步计划
* UV-specific label taxonomy设计与生成
* 三模态信息画像与模态对比
* chemistry-aware多模态融合
* 完整分子结构候选与Top-k
* 实验域数据（NIST、API-Raman）验证与微调
* 开放集识别与可解释性分析

## 2026-10-24
### 完成内容
* 冻结UV-Vis化学语义标注schema v1.0 FINAL（8层166 features、48条一致性规则、uv_pi_system_graph定义）
* 编写并运行`scripts/build_qm9s_uvvis_annotations.py`（builder v1.0.1）
* 129817个样本全部标注成功（0失败，172警告），输出`processed/qm9s/uvvis_annotations_v1_0_1/`（58二值+73数值特征）
* 完成标注统计（`metadata/uvvis_annotation_statistics_v1_0_1.csv`）与按split审计（`metadata/uvvis_label_split_audit_v1_0_1.csv`）
### 当前进度
* UV专属化学语义标注v1.0.1完成；"UV不是弱，而是shared generic标签不匹配"的假设进入可验证阶段
* QM9S化学空间事实：cumulated_unsaturation=0、N=N=0、羧酸/酰氟/酸酐=0、多独立芳香体系=0、biaryl=0；nitro仅130例（SPARSE）
* 大部分标签通过计数筛查（COUNT_SCREEN_PASS），少数为SPARSE或NO_TRAIN_POSITIVES
### 下一步计划
* 基于审计冻结UV-specific labels v1（active/auxiliary/reserved判定 + 人工抽样核查）
* UV-specific单模态基线
* shared vs specific对照
* 三模态信息画像与模态对比
* chemistry-aware多模态融合

## 2026-11-14
### 完成内容
* 冻结UVSPEC15标签集（15个UV专属共轭/发色团标签），生成`processed/qm9s/prepared/uvspec15_labels.npy`（129817×15）与provenance manifest
* 完成UVSPEC15单模态基线三随机种子训练（seed 42/123/2026）、阈值校准、完整BN诊断、BN重校准与BN后阈值校准（普通BCE与Weighted BCE各3 seeds）
* 完成Weighted BCE三随机种子对照，确认不采用
* 完成shared vs specific正式对照：同一UV光谱、同一backbone、同一split，仅替换标签集，UVSPEC15显著优于UV-v1 shared
* 归档`UVSPEC15_v1_experimental_strategy.md`、`uvspec15_repro_protocol.md`、`uvspec15_ablation_registry.md`、`uvspec15_label_guide.md`
### 当前进度
* UVSPEC15主方案BCE + Recalibrated BN + Validation-F1：Test Micro-F1 0.6568±0.0138、mAP 0.5728±0.0203、Macro-AUROC 0.9384±0.0040；shared vs specific对照成立
* 结论：UV-Vis在共享14类标签上的弱势主要来自标签集不匹配，而不是UV光谱本身缺乏结构信息；BN重校准显著降低三seed方差
* IR/Raman的BN审计尚未同步，多模态融合尚未开始
### 下一步计划
* 完成IR v1同构审计与冻结
* 完成Raman v1同构审计与冻结
* 启动Line B三模态信息画像

## 2026-11-15
### 完成内容
* 完成IR v1完整方法学消融：6个独立模型（BCE/WBCE × seed 42/123/2026）、6次Full BN Diagnostic、6份Training-only BN重估checkpoint、12次Validation逐标签F1阈值校准、24条件汇总（48条split-level、672条逐标签）
* IR主方案确定为BCE + Original BN + Validation-F1；备选BCE + Recalibrated BN + Validation-F1；固定基线BCE + Original BN + 0.5
* 补齐`UVSPEC15_v1_final_decision.md`，统一IR与UVSPEC15的Final Decision、Ablation Registry与Repro Protocol结构
* 归档废弃的IR专用复杂方案与旧阈值脚本；原路径改为立即非零退出的弃用入口
### 当前进度
* IR v1冻结：Validation Micro-F1 0.9505±0.0025，Test Micro-F1 0.9364±0.0054；24条件、48条split-level、672条逐标签记录齐备
* 观察到阈值校准的Validation增益未稳定迁移至Test（Test −0.0011～−0.0042），如实记录，不以Test反向调整配置
* UVSPEC15 v1 Final Decision同步完成（Test Micro-F1 0.6568±0.0138）
### 下一步计划
* 完成Raman v1同构审计
* 提交IR/UVSPEC15归档
* 启动Line B

## 2026-11-16
### 完成内容
* 完成Raman v1同构审计：6个独立模型、6次Full BN Diagnostic、6份Training-only BN重估checkpoint、12次阈值校准、24条件汇总（48条split-level、672条逐标签）
* 落地Raman数值审计与gate policy v5（Gate A 10项 + Gate B六项1e-3）；修复Gate A第09项写盘顺序缺陷，完成FP16历史读数1.086e-3 → 1.080e-3的算术勘误，冻结manifest保持原样
* 新增`Raman_v1_final_decision.md`、`raman_ablation_registry.md`、`raman_repro_protocol.md`
### 当前进度
* IR v1、UVSPEC15 v1、Raman v1全部冻结：各6模型、24条件、48条split-level；逐标签记录IR 672行、UVSPEC15 720行、Raman 672行
* IR主方案Test Micro-F1 0.9364±0.0054；UVSPEC15主方案Test 0.6568±0.0138；Raman主方案WBCE + Recalibrated BN + Validation-F1：Validation Micro-F1 0.922034±0.002103、Test 0.914113±0.006869
* Raman主方案相对备选的Validation领先低于跨seed SD，不作显著性宣称
### 下一步计划
* 启动Line B：先做B0资产审计与协议设计，再进入B1 Validation导出

## 2026-11-17
### 完成内容
* 完成Line B B0只读资产审计：核查40份checkpoint、22份逐标签Test CSV、三模态split/row_index/标签一致性、UVSPEC15列顺序与support；输出`metadata/line_b_b0_*`与`line_b_b0_asset_audit.md`
* 完成协议v0.2：拆分`positive_or_fusion`与真实Oracle，明确scaffold聚类Bootstrap与undefined处理，记录B0历史Test接触边界，拆分UV边际/互补，阶段统一为B1–B5
* 完成B1基础设施与6个CPU合成测试；Shared14九模型FP32 Validation导出（各12981行），9/9对齐/哈希/checkpoint-BN不可变性检查通过，重复前向bitwise一致
* 输出B1九模型指标、逐标签与模态汇总、prediction inventory/resource/audit/code hashes；新增`line_b_b1_shared14_validation_report.md`
### 当前进度
* B0审计与协议v0.2完成；B1初版Validation导出完成，但发现`EXP-UVVIS-001-SEED2026`实际使用Seed 42，UV唯一config seeds为{42,123}，留待审核处理
* 未训练新模型、未访问/推理Line B Test、未重估BN、未拟合阈值；B2/B3未启动
### 下一步计划
* 人工审核B0 v0.2与B1初版结果，决定UV Seed2026处理方式
* 审核通过后按B1→B2→B3→B4→B5推进

## 2026-11-18
### 完成内容
* 纠正UV Shared14 Seed2026配置错误：旧实验实际`SEED=42`，完整归档至`archive/2026-11-17/UVVIS-SHARED14-INVALID-SEED2026/`并弃用旧指标；修正训练脚本为`SEED=2026`，沿用原编号完成重训、历史格式FINAL TEST与B1 FP32 Validation重导
* 重建UVVIS-v1 Test三seed汇总：Micro-F1 0.5158±0.0067、mAP 0.5126±0.0011、Macro-AUROC 0.8526±0.0016；修正版成为唯一`runs/UVVIS-v1-FINAL/`
* 完成B2训练代码与正式训练：共享Validation-only训练模块，IR/Raman × seed 42/123/2026共6个模型；固定UV 103853 split、15类UVSPEC15、BCE、Original BN、0.5、Validation mAP选模；36/36资产、manifest、best epoch、early stopping与Test隔离检查通过
* 完成B3统一接口与门禁：`training/line_b/common.py`支持modality × label_set；导出/评价/汇总支持14/15维；强制注册run ID与seed、数组实际SHA256、权威row_index/labels/label_names、重复推理0.0/bitwise、checkpoint/BN不变性；完成负向sanity
* 完成B3 18模型FP32 Validation导出与261条Validation-only逐标签F1阈值校准（Shared14 126 + UVSPEC15 135）；固定0.5为主评价，Validation-F1为同集次评价
* 完成B3-A正式互补性分析：TP/TN/FP/FN、错误交集、FN rescue、FP correction、new FP/FN、条件正确率、positive OR、真实Oracle与三模态独特纠错空间；18模型对齐、双阈值政策、14/15标签全覆盖
* 完成B3.5-A代码溯源与非破坏性复现：261条阈值与12个B3-A CSV在临时目录复现，正式产物树哈希前后不变；新增`B3/code_provenance.json`，历史执行代码SHA明确为unknown
* 完成B3.5-B统一只读校验：18/18模型、261/261阈值、B3-A 14文件、B1/B3 audit、code provenance、原始prepared/结构资产全部通过；输出`b3_5b_manifest_verification.json`与`_v2.json`
* 完成B3.5-C1/C2 Validation-only分析：C1实现scaffold簇配对bootstrap基础设施，20次/任务sanity通过（Test正式2000次留待B4）；C2完成McNemar/Holm、六方向条件互补、逐分子错误分布、Spearman、hard sample/Jaccard、分子exact-match、sample-label Oracle、OR增益与高置信度FP/FN诊断
* 完成B3.5-D1结构子群基础设施：Training共现、hierarchy/语义组、22个非空子群定义与互斥覆盖断言、支持度门禁、子群AP/AUROC/F1、条件互补/Oracle/OR三seed汇总、逐标签bootstrap；每子群20次scaffold bootstrap sanity通过，未写正式Test产物
* 完成B3.5-D2 Validation典型分子报告工具：22子群×2选择位置、原生RDKit PNG/SVG、每分子独立目录与metadata、三模态光谱、统计表、图与完整报告；Smoke/Full及独立验证通过；明确为非B4/B5正式报告
### 当前进度
* B1–B3完成：18模型Validation资产、261条阈值、B3-A正式输出、B2六模型与统一门禁均已归档
* B3.5 A/B/C1/C2/D1/D2完成：代码溯源、manifest校验、Bootstrap基础设施、扩展互补性、结构子群与Validation报告工具均通过；Test未被访问
* 正式Test导出、FREEZE、2000次Test Bootstrap与B4/B5尚未开始
### 下一步计划
* 完成B3 FREEZE与B0 v0.2 FINAL定稿
* 启动B4.1 Test预测导出，随后按B4.2→B4.3→B4.4→B4.4 Supplement→B5推进

## 2026-11-19
### 完成内容
* 修复原始科研环境`spectra-db`的RDKit原生绘图故障：根因为`libglib`与`libintl`共享`Library/bin/intl-8.dll`，clone对齐`libglib 2.90.1`时该文件被删除，导致`fontconfig → cairo → RDKitMolDraw2D`依赖链断裂
* 仅执行`conda install libintl=0.22.5=h5728263_4`，`intl-8.dll`恢复为conda-forge版本（224256 B，SHA256 `19B198C1…`）；`rdMolDraw2D`导入、Cairo PNG、SVG、Pillow解码与项目四个样本渲染全部通过，Python/RDKit/PyTorch/CUDA/PyG/Pillow版本未变
* 记录修复后的硬性约束：禁止对`libglib`执行force-reinstall/install/update；禁止未经评估升级`libffi`；禁止未经评估切换Python构建；任何相关conda操作前必须dry-run，操作后复核`intl-8.dll` SHA256
* 完成工作区外历史资产迁移：1739文件、190,543,006 bytes迁入`runs/LINE-B-ANALYSIS/validation_development/`与`runs/environment_validation/rdkit/20261119/`，逐文件SHA256一致；重复/被取代运行803文件、46,747,421 bytes归档至`archive/2026-11-19/line-b-relocation-duplicates/`
* 完成B3.5-D2 R2工作区原生化与路径安全补丁：Builder/Verifier支持工作区内输出、中文路径、历史路径relocation解析、MOL/SDF独立解析、metadata与Manifest outputs边界校验；R1保持不可变，R2保持669文件
### 当前进度
* 原始科研环境已恢复RDKit原生绘图，可继续B3.5-D2与B4.4 Supplement结构渲染；回滚环境`spectra-db-pre-rdkit-fix`（5.83 GB）保留
* B3.5-D2 R1/R2报告与图像一致；D2仅保留R1 final为活跃历史资产，R2保持669文件
* Line B正式Test仍未开始
### 下一步计划
* 完成B3 FREEZE与B0 v0.2 FINAL定稿
* 启动B4.1 Test导出与B4.2–B4.4分析

## 2026-11-20
### 完成内容
* 完成B3 FREEZE：修复`verify_line_b_manifests.py`对`runs/LINE-B-ANALYSIS`的整树摘要误判，改为对14个权威B3-A文件逐文件校验并重建历史摘要；`validation_development/`（C1 8 + C2 36 + D1 52 + D2 8931 = 9027文件）明确识别为快照后追加资产
* 定稿B0 v0.2 FINAL（SHA256 `713fa92f…`），生成`FREEZE.json`（SHA256 `65a84959…`，status=FROZEN、phase=B3）：18/18模型、261条阈值、B3-A 6+6输出、212项资产路径/大小/SHA256；预检与写入后复验`PASS 10 / FAILED 0 / ACCEPTED 4`，18/18、261、正式根前后不变、Test零访问
* 完成B4.1 Test预测导出：18个冻结模型各导出一次，每模型12981行，72文件/18,969,279 B；FREEZE哈希门禁、模型身份校验、重复推理bitwise一致、checkpoint/BN不变；`test_access_log.json`18条，`blind_test_claim=false`、`result_classification=exploratory/post-hoc`；独立验证PASS 466/466
* 完成B4.2 Test性能评估：18模型×2 Task，主F1政策固定0.5、次政策冻结Validation-F1，AP/AUROC阈值无关；Shared14 IR/Raman/UV-Vis Micro-F1 0.9405/0.9151/0.5159、mAP 0.9695/0.9551/0.5125；UVSPEC15 IR/Raman/UV-Vis Micro-F1 0.9512/0.9538/0.6108、mAP 0.9709/0.9760/0.5380；17文件/1,841,098 B，独立验证PASS 8,374/8,374
* 完成B4.3正式Test scaffold-clustered paired bootstrap：2853个Test scaffold、2000次重采样、固定RNG 20261117，18模型/3 seed/全部标签/3组比较共用同一draw matrix；AP/AUROC按draw count加权，undefined不填补，F1两政策，95% percentile CI，Seed SD ddof=1；Shared14 UV−IR AP −0.4570 [−0.4871,−0.3857]，UVSPEC15 UV−IR AP −0.4329 [−0.4910,−0.3931]；独立验证PASS 1,144/1,144
* 完成B4.4 Test错误互补性与结构子群：pairwise TP/FP/FN/TN、错误Jaccard、A/B-only、FN rescue、FP correction、new FP/FN、McNemar exact + Holm、Positive OR/AND、真实Oracle、六方向条件互补（2000次bootstrap，复用B4.3 draw）、sample-level、hard 10%、高置信度错误与结构子群（D1定义，子群内500次bootstrap）
* B4.4主要结果：macro错误Jaccard 0.049–0.101；Oracle any-correct 0.9968/0.9989、exactly-one 1.49%/0.55%、all-wrong 0.32%/0.11%；IR/Raman同时错误而UV正确的pair为509/205，但UV rescue 0.469/0.498低于边际0.880/0.925，delta −0.411/−0.426，95% CI全负；三模态OR F1比best_single低0.06–0.23；Shared14 19/21支持子群以IR最优，UVSPEC15 16/21以Raman最优；全部84个fixed-0.5子群UV比较CI上界<0；独立验证PASS 1,127/1,127
* 完成B4.4 Supplement典型分子分析：固定Seed 42/0.5，按B0 §7.6选择每个非空子群的1个median-confidence correct与1个最高-confidence error；两Task各22个非空子群、44案例，共88案例；原生RDKit PNG/SVG、prepared真实光谱轴、完整metadata与输入SHA；358文件/9,356,623 B，独立验证PASS 263/263；B4.4树SHA `d3e69052…`未变
* 完成B5 Phase 0预检与正式报告：388文件/12,643,790 B（19表、11图、88案例）；修复三个WARN——明确B4.3 CI为配对差值CI而非绝对性能CI、明确H3的`only_UV/only_IR/only_Raman × 结构子群`富集未直接检验、补充AP/AUROC≠化学信息总量与QM9S计算域≠NIST/SDBS/API-Raman实验域等边界
* B5最终结论：H1 PARTIAL SUPPORT（IR/Raman>UV的边际优势成立，但振动标签差距未更大）；H2 REJECTED（UVSPEC15 UV未优于IR/Raman）；H3 PARTIAL SUPPORT（错误集合互补，但Positive OR未超过best_single、UV条件rescue低于边际、子群独家正确富集未检验）；H4 DESCRIPTIVELY SUPPORTED（最佳模态随Task与结构子群变化）
* B5独立验证PASS 67/67；报告SHA `398c0481…`、verification `70eae468…`、asset_manifest `a7e5910b…`；所有Test结果标记exploratory/post-hoc，不作为confirmatory evidence
* 完成Line B Git归档：分支`archive/line-b-2026-11-20`，commit `ab1e85dd0274e803bae074fc19acce47f6feb142`（parent `f0395ad`）；1173个新增文件、内容143,591,799 B，加6个已跟踪未修改文件后共1,179路径/143,780,373 B；9处既有尾随空格作为格式例外保留；D类`CHANGELOG.md`/`TODO.md`/`.codexignore`未纳入，已推送至远端分支 archive/line-b-2026-11-20
### 当前进度
* Line B B0–B5全部完成并归档；B5正式报告通过独立验收；Test结果仅为exploratory/post-hoc
* 三模态信息画像的核心结论已形成：IR/Raman在Shared14与UVSPEC15标签上均强于UV-Vis；UV-Vis在UVSPEC15上未表现出预期优势；错误集合存在差异，但条件互补与Positive OR均不足以支持“UV带来稳定增量”的结论
* QM9S为计算光谱域，尚未进行NIST/SDBS/API-Raman实验域验证；典型分子分析仅为定性案例，不是XAI或统计证据
### 下一步计划
* Line C：先做naive concatenation/fixed-weight对照，再做generic attention/gating，最后实现chemistry-aware routing与消融；所有融合必须与best_single比较，并使用scaffold-aware不确定性
* Line D：在融合证据成立后进入完整结构候选与Top-k
* Line F/G：缺失/噪声鲁棒性与实验域验证
* Line H/I：开放集识别与可解释性

## 2026-12-08
### 完成内容
* **Line C 协议正式冻结（`line-c-v1.0`）**：新增 `runs/LINE-C-C0-PROTOCOL-FINAL/`，冻结 11 份协议产物 + `final_errata.md` + 完整依赖链 `experiment_dependency_registry.json`；`FREEZE.json` 状态 `FROZEN`（`approved_by: null`，批准来源为人类指令，未记录姓名）。
* **C0-B-R2 → FINAL 的六项补正**（E1–E6）：C6 `aux_dualhead_chem_label` 继承化学语义输入（12 条记录）；C6 梯度边界与预登记评价；Generic Attention 输出投影与 `B×M×M` / `dim=-1`；原始 Embedding 与 Train-only z-score 分层；模态遮蔽政策（MASK-UV 同步屏蔽 15 维语义条件）；HC6 触发条件与 `nitro` 固定排除。
* **矩阵**：192 条实验（144 训练型 / 48 仅评估或干预），相对 Draft.2 仅 42 行按批准项变化（36 条 C6 + 6 条 attention 形状），实验 ID 集合与数量不变。
* **预检与负向测试**：`protocol_preflight.py` 扩展至 36 项（含 C6 语义继承、λ 同构、额外 Encoder 记账、Attention 一致性、依赖实际哈希核验、历史产物不可变），36/36 PASS；`negative_tests.py` 18 项（含“硬 FAIL 不得写 FREEZE.json”），18/18 PASS。
* **C1-A 基础设施**：新增 `training/line_c/{common,extract_embeddings,verify_embedding_cache,synthetic_tests}.py` 与 `training/line_c/datasets/multimodal_embedding_dataset.py`（未修改既有 CNN / Dataset 源码）。
* **C1-B 全量提取**：18 个冻结模型的 Train（103,853）+ Validation（12,981）256 维 FP32 Embedding 写入 `cache/line_c/embeddings/`，数据区 **2,153,484,288 字节**；18/18 Head Replay **max|Δ| = 0.0**；源谱抽查 0.0；A1–A11 + M6 全部通过（`runs/LINE-C-C1-EXTRACT/acceptance.json`）。
* **文档同步**：AGENTS.md、TODO.md、README.md 更新 Line C 状态（协议冻结、C1 完成、C2 未启动）。
### 关键调查与修正
* 首次全量提取在 `EXP-IR-001-SEED123` 触发硬门禁（replay 1.73e-6 > 1e-6）：根因为 replay 以整矩阵 GEMM 计算，cuBLAS 累加顺序与冻结导出的 batch 512 不同；改为按 512 分批后 18/18 均为 **0.0**，**容差未放宽**。
* M6 抽查首版以 batch 8 前向，在 `cudnn.allow_tf32=True` 下出现约 3e-3 假差异；改为连续 512 行/批后为 0.0。
* 环境问题：本环境 numpy 的 BLAS matmul 会崩溃（`0xC06D007F`），C1 全部矩阵运算改用 torch；后续脚本须避免 `numpy @` / `np.dot`。
### 当前进度
* Line C 协议已冻结，C1 已通过验收；C2-pre / C2 尚未启动，需人工批准。
### 下一步计划
* C2-pre（CPU 架构实例化验收）→ C2（concat / 概率平均 / best_single 基线）→ C3–C7 → C8。
* C7 前恢复结构库主表，否则结构子群分析标记 NOT EXECUTED。

## 2026-12-08（C1-R1 / C2-pre / C2）
### 完成内容
* **C1-R1 补强**（`runs/LINE-C-C1-VERIFY-R1/`）：严格 Embedding 资产加载器（逐模态 row_index 与权威 split 逐元素一致、manifest 与缓存交叉校验、局部位置与全局 row_index 显式区分、Test 拒绝）；`replay_max_abs_error` 增加形状/有限性/[0,1] 校验并对 NaN 抛错；独立复核 18/18 通过（B1–B12 + A10/A11），36 个 Embedding / 36 个索引 / 18 个统计量文件哈希与 manifest 一致，数据区 2,153,484,288 字节，mean/std 独立重算偏差 < 5e-7，replay 0.0；负向测试 22/22。
* **C2-pre 架构验收**（`runs/LINE-C-C2-PRE/`）：实现 `training/line_c/models/fusion.py`、模型工厂与 `metrics.py`；144/144 训练型记录参数量与正式矩阵一致；门控形状/Softmax 维、λ 同构 12/12、辅助损失梯度边界 12/12、UV 遮蔽移除语义 6/6、数据集行映射通过。
* **C2 基础融合实验**（`runs/LINE-C-C2/`）：42 个训练 run（2 Task × 3 Seed × 7 配置）+ 30 个评价条件；2,000 次 scaffold bootstrap（RNG 20261207，共享抽样，整次 undefined 规则）。
### 主要结果（Validation-only，exploratory）
* Shared14：concat MLP 三模态 Macro-AP 0.9838±0.0039，双模态 0.9807±0.0023，best_single(IR) 0.9613±0.0063，单模态重训头(IR) 0.9508±0.0035。
* UVSPEC15：concat MLP 三模态 0.9807±0.0013，双模态 0.9770±0.0022，best_single(Raman) 0.9557±0.0005，单模态重训头(Raman) 0.9428±0.0014。
* UV 增量：学习型 concat 3m−2m 为正（Shared14 +0.0031，CI [0.0009,0.0055]；UVSPEC15 +0.0037，CI [0.0021,0.0057]）；固定概率平均 3m−2m 为负（−0.0026 / −0.0067，CI 不含 0）。
* Train/Val 差距：concat MLP 训练子样本 Macro-AP 达 1.0000，Val 0.98 → 二级过拟合风险需在 C7 关注。
### 修正
* `generic_attention` 漏建模态投影、`aux_dualhead_chem_label` 使用线性头 → C2-pre 拦下并修正（矩阵数字未改）。
* 逐标签阈值搜索由 O(unique×N) 改为排序前缀 O(N log N)；Bootstrap AP 改为加权前缀实现（与 sklearn 偏差 5.6e-17）。
* 环境：numpy BLAS matmul 仍会崩溃（0xC06D007F），全部矩阵运算使用 torch。
### 当前进度
C1-R1、C2-pre、C2 完成；C3 未启动。未访问 Test，未修改冻结协议/Line A/B 模型/C1 原始缓存。
### 下一步计划
* 人工复核 C2 后启动 C3（generic gating / attention）。
* C7 前恢复结构库主表。

## 2026-12-08（C2-R1 统计补正与文档修复）
### 完成内容
* **CHANGELOG 时间顺序修复**：两个 2026-12-08 区块由顶部移至文件末尾，顺序为 `## 2026-12-08`（协议冻结 / C1）→ `## 2026-12-08（C1-R1 / C2-pre / C2）`；2026-06-13 … 2026-11-20 历史逐字不变，历史前缀重建 blob SHA-1 保持 `417a6cbc12d4efc7b663b58f782e0ffe2ce38289`。
* **Bootstrap AP tied-score 缺陷修复**（`training/line_c/bootstrap_ap.py`）：按唯一预测分数分组、组末更新 Precision/Recall；与 sklearn 在 `sample_weight` 与显式重复两种口径下误差 ≤ 1e-10；算法测试 16/16，真实 scaffold draw 最大偏差 5.6e-17。
* **Validation-F1 阈值修复**（`metrics.best_f1_thresholds`）：仅在唯一概率值组末计算 F1、并列取较小阈值、返回前用 `p >= threshold` 回验实际 F1；1044/1044 个标签阈值通过回验。42/42 训练条件原保存阈值次优（598/609 个标签阈值变化），以原保存阈值复算的 Macro-F1 最大提升 **+0.00290590**。
* **30 个零训练条件资产生成并核验**（`runs/LINE-C-C2-VERIFY-R1/conditions/`）：best_single 6 个、等权概率平均 24 个；核验冻结 Line B 概率哈希、row_index、标签顺序、有限性与范围；平均概率而非 logits；best_single 固定 Shared14=IR、UVSPEC15=Raman，未重新选择。
* **全量统计重算**（`c2_r1_pipeline.py`）：72 条件指标、逐标签指标、三 seed mean±sample SD、26 条配对差（新增 `probavg_3m − best_single`）、2,000 次 scaffold bootstrap（RNG 20261207，2,852 个 Validation scaffold，任务/Seed/条件共享 draw，draw matrix 与其 SHA256 落盘，逐重复有效标记与效应量落盘，逐标签 CI 落盘）。
* **敏感性分析**：Shared14 固定排除 `nitro` → best_single 0.976303、concat_mlp_2m 0.988833、concat_mlp_3m 0.990697、3m−best_single +0.014394、3m−2m +0.001864，与上层独立参考值一致；另报 support-weighted Macro-AP。
* **回归测试**：负向测试 22/22（修正测试脚本大小写键 `features['IR']` → `features['ir']`）；C2-pre-R1 144/144 参数量一致、gate/aux 形状硬门禁、UV 双通路遮蔽 6/6、辅助梯度边界含主头 bias 12/12（`runs/LINE-C-C2-PRE-R1/`）。
### 科学结果表述修正
* Shared14 concat MLP 的 UV 增量**并非三个 Seed 均为正**：Seed42 +0.007317、Seed123 +0.002641、**Seed2026 −0.000527**；UVSPEC15 三个 Seed 均为正。
* 三模态 MLP 相对 best_single 在两个任务上均为 **3/3 Seed 正增益**（Shared14 +0.0176/+0.0273/+0.0225；UVSPEC15 +0.0270/+0.0237/+0.0242）。
* 训练子样本 Macro-AP 为 0.9995–1.0000（**接近** 1.0，非严格等于）；Train/Val gap 存在，但**不能仅凭该差距确定二级过拟合的程度与来源**。
* 旧 Bootstrap CI 与修正后 CI 基本一致（最大变化 1.1e-4），点估计变化为 0（AP/AUROC/F1@0.5 差异均为 0）；**旧 CI 不再作为正式证据**，正式证据为 C2-R1 产物。
* C2 未验证动态门控或 chemistry-aware routing；全部结论仍为 Validation-only、exploratory。
### 修正
* 废弃 `finalize_c2.py` 的“删除后重写 + `finite_probabilities` 硬编码 True + 仅按数量判定 PASS”模式；改用严格验收器（ID 集合与冻结矩阵精确对应、逐条件哈希/对齐/范围、阈值回验、bootstrap 自检、draw matrix、原 C2 资产哈希不变）。
* C2 训练期实际执行代码字节已不可恢复，`code_provenance.json` 标记 `c2_training_code_status = unknown`，不以当前源码冒充历史执行版本。
### 当前进度
C2 训练完成；C2-R1 统计补正完成；C3 未启动。
### 下一步计划
* 等待人工验收 C2-R1；经批准后再启动 C3（generic gating / attention）。

## 2026-12-08（C3-pre / C3 / C4）
### 完成内容
* **C3-pre 统计与工程补正**（`runs/LINE-C-C3-PRE/`）：修正 C2-R1 per-label `point` 字段（新增 `point_estimate` 与 `bootstrap_mean`，nitro 0.127686429 / 0.147909537 与参考一致）；支持度加权 Macro-AP 改为完整 14/15 标签（0.985130178 / 0.991630258 / 0.993350034）；新增统一统计模块 `validation_stats.py`；旧 `evaluate_fusion.py`、`finalize_c2.py` 增加显式弃用守卫；Line B FREEZE `65a84959…` 与 18 份概率/标签/索引哈希、24 个概率平均重算、C1 18 份 Embedding 实际重验全部通过；共用 draw matrix `e52fe758…`（2,000×2,852）与 scaffold 顺序哈希登记；回归 22/22 + 144/144 + 16/16 + 20/20。
* **C3 通用门控/注意力训练**（`runs/LINE-C-C3/`）：static_weight、sample_gate、generic_attention × 2 Task × 3 Seed = **18 run**；参数量 100,497/100,626、150,161/150,290、166,542/166,671 全部与矩阵一致；训练前源码快照已保存。
* **C4 标签级动态权重**（`runs/LINE-C-C4/`）：label_gate × 2 Task × 3 Seed = **6 run**；参数量 209,848 / 210,748 与矩阵一致；gate 形状 `[12981, L, 3]`、Softmax dim=2。
* **联合评价**（`runs/LINE-C-C3-C4-ANALYSIS/`）：24 条件指标、逐标签指标、28 条对照（含 10 条指定对照）、2,000 次共用 scaffold bootstrap、gate/attention 诊断、敏感性分析、严格验收 PASS（14/14）。
### 主要结果（Validation-only，exploratory）
* Shared14：static_weight 0.9803±0.0025、sample_gate 0.9705±0.0102、generic_attention 0.9764±0.0028、label_gate 0.9801±0.0058；best_single 0.9613、C2 concat MLP 3m 0.9838。
* UVSPEC15：static_weight 0.9765±0.0015、sample_gate 0.9684±0.0056、generic_attention 0.9714±0.0016、label_gate 0.9658±0.0013；best_single 0.9557、concat MLP 3m 0.9807。
* **样本级动态门控没有超过静态权重**：sample_gate − static_weight = −0.0098 [−0.0150,−0.0069]（Shared14）、−0.0081 [−0.0136,−0.0038]（UVSPEC15）。
* **标签级相对样本级无可分辨收益**：label_gate − sample_gate = +0.0097（CI 跨 0）/ −0.0026（CI 跨 0）。
* **四种门控/注意力在两个 Task 上均低于简单 concat MLP 3m**（CI 不含 0），但均高于 best_single（Shared14 sample_gate 的 CI 跨 0）。
* Gate 诊断：static 权重逐行完全相同（max row diff = 0.0），UV 权重 0.09–0.17；sample_gate 在 Shared14 把 UV 压到 ≈0（1.9% 单模态塌缩），UVSPEC15 45.4% 单模态塌缩；Shared14 seed123 完全塌缩为纯 Raman；attention 近似自注意力（对角 0.76 / 0.53）。
* **HC3 待完成**：`sample_gate − capacity_matched_mlp` 所需模型属 C7，未训练。
### 修正
* C3/C4 验收 `gate_shapes_ok` 曾因 `cross_seed_stability` 条目缺少 `config` 字段抛错；已修复并用 `c3c4_finalize.py` 从既有产物重建验收（未重跑 bootstrap）。
* `seed_summary.csv` 初版按 config 聚合导致 single_head/probavg 跨模态混淆；已按 modalities 重新聚合。
### 当前进度
C2 训练与 C2-R1 补正完成；C3-pre、C3（18 run）、C4（6 run）与联合评价完成；**C5 未启动**。
### 下一步计划
* 等待人工验收 C3+C4；经批准后启动 C5（chemistry-aware routing）。

## 2026-12-08（C5-pre / C5）
### 完成内容
* **C5-pre 模态遮蔽缺陷修复**：`models/fusion.py` 改为先置零被遮蔽 Embedding、再置零其投影输出、再构造 c；`MASK-UVVIS` 同步置零语义条件；Gate 被遮蔽列严格为 0 并重新归一化；分母为零时仅未遮蔽模态等权（`[0,0,1]` → `[0.5,0.5,0]`）。20/20 遮蔽回归测试通过（6 个已训练 C4 checkpoint × 3 种 mask + 随机非零 Gate + 极端坍缩 + mask=None 与已保存预测一致）。
* **C5 条件缓存**（`cache/line_c/conditions/`）：3 个 seed 的 semantic（冻结 UVSPEC15 UV 头预测后再 Train-only z-score）、matched（固定随机投影 R SHA256 `6d3026c8…` + 独立统计量）、permutation（Train/Val 独立双射置换）；冻结头 replay 3/3（最大差异 0.0）。
* **C5 训练**（`runs/LINE-C-C5/`）：chem_sample_gate、chem_label_gate、chem_label_gate_matched、chem_label_gate_permuted_train、label_gate_2m × 2 Task × 3 Seed = **30 run**；参数量与矩阵 30/30 一致；三个 chem-label 变体同 Task/Seed 初始化哈希完全相同。
* **推断置换**：6 个 `chem_label_gate_permuted_infer` 条件复用同一 checkpoint，仅置换 Validation 语义行。
* **联合评价**（`runs/LINE-C-C5-ANALYSIS/`）：36 条件指标、13 条对照 + Family 4 复合差值、2,000 次共用 scaffold bootstrap、gate 诊断与逐标签关联；验收 PASS（15/15）。
### 主要结果（Validation-only，exploratory）
* Shared14：chem_label_gate 0.9812±0.0045、matched 0.9805、permuted_train 0.9796、chem_sample_gate 0.9755、label_gate_2m 0.9748；best_single 0.9613、concat MLP 3m 0.9838。
* UVSPEC15：chem_label_gate 0.9623±0.0059、matched 0.9637、permuted_train 0.9630、chem_sample_gate 0.9678、label_gate_2m 0.9612；best_single 0.9557、concat MLP 3m 0.9807。
* **HC4 未获支持**：vs matched 的 CI 均跨 0（+0.0007 / −0.0014），vs permuted_train 亦跨 0；但 vs permuted_infer 稳定为正（+0.0017 [+0.0002,+0.0029] / +0.0016 [+0.0009,+0.0027]），说明模型**使用**了语义条件，但不证明真实化学语义优于等维随机投影。
* **相对普通 label_gate**：Shared14 +0.0011（CI 跨 0）、UVSPEC15 −0.0035（CI 不含 0）；**相对 concat MLP 3m** 两个 Task 均更低（−0.0026 / −0.0184）。
* **HC6 NOT_APPLICABLE**：两个 Task 的 delta_concat 均为正（+0.0029 / +0.0037），负迁移前提不成立；仍报告 delta_chem（+0.0055 / +0.0010）与 delta_mitigation（+0.0026 / −0.0027）。
* 坍缩（样本–标签对）：chem_label_gate 43.23% / 70.21%，普通 label_gate 47.74% / 67.97%；语义条件未稳定降低坍缩。
### 修正
* **C3/C4 勘误**（`runs/LINE-C-C5-PRE/c3_c4_errata.md`）：新增阈值数应为 348（非 1044）；sample gate 坍缩须按三 seed 平均（Shared14 34.57%，UVSPEC15 34.35%）；label gate 统计单位为样本–标签对；sample_gate−static_weight 六组逐 seed 全为负；label_gate−concat MLP 29 个标签 ΔAP 全为负。
* C3/C4 `bootstrap_effects.npz` 的 per_label 仅 [1,L]（点估计而非逐次效应量），已在 `runs/LINE-C-C5-PRE/c3c4_per_label_bootstrap*` 补算 [B,L] 效应与有效标记。
* `c3c4_finalize.py` 增加防护：默认拒绝重建/覆盖历史 acceptance（需 `LINE_C_ALLOW_REBUILD_ACCEPTANCE=1`）。
### 当前进度
C1–C4 与 C2-R1 完成；C5-pre、C5（30 训练 + 6 干预）与联合评价完成；**C6 未启动**。
### 下一步计划
* 等待人工验收 C5；经批准后启动 C6（UV 专属辅助监督）。
