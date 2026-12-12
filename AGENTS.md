# SpectraDB Agent 工作说明 最近修改：2026-12-12 18:20 (UTC+8)

## 1. 项目定位

SpectraDB 是一个面向有机小分子多模态光谱分析与分子结构推断的数据库和模型建设项目。

项目目标是建立统一的多模态光谱数据库，并实现从光谱推断分子结构信息：以单模态 1D-CNN 模型（IR、Raman、UV-Vis）为基础，按各模态的化学证据分工进行 chemistry-aware 自适应融合，逐步输出官能团/结构特征、完整分子结构候选与分子结构可视化，最终实现模型可解释性分析。

官能团预测只是中间结构信息，不是最终目标。

核心关联标识包括：

- CID
- SMILES
- InChIKey
- CAS
- 分子式
- 数据源内部 ID

当前重点光谱模态包括：

- IR
- Raman
- UV-Vis

当前数据源包括：

- QM9S：IR、Raman、UV-Vis 主要计算训练数据（约 13 万分子）
- GDB-9-Ex：备用外部域/方法迁移数据集（约 9.7 万分子，激发态能量与振子强度），当前不参与训练
- NIST：实验域 IR、UV-Vis 数据，用于后续微调与测试
- API-Raman：实验 Raman 数据（约 3500 个化合物）

当前不使用：

- GDB-9-Ex 不参与当前主线训练（保留为备用外部域/方法迁移数据集）
- QMe14S（已退出当前方案）
- SDBS（已暂停）
- 大规模随机采样数据

---

## 2. 当前项目阶段

**已完成**

- 第一阶段（数据体系与单模态模型）：完成；IR-v1、Raman-v1、UVSPEC15-v1 均已冻结归档。
- Line A（UV 专属语义与 UVSPEC15 基线）：完成。
- Line B（三模态信息画像 B0–B5）：完成并通过独立验收，归档于 `archive/line-b-2026-11-20`（commit `ab1e85dd…`）。
- Line C：正式协议 `line-c-v1.0` 已冻结（`runs/LINE-C-C0-PROTOCOL-FINAL/FREEZE.json`，SHA256 `120a27cc…`）；C0–C8 全部完成，正式 Test 一次性预测、修正版 2000-draw 统计与最终报告通过独立验收；下一阶段路线待人工确定。

**进行中**

- 无进行中的训练或评价任务。

**未启动**

- 下一阶段训练（Line D / 外部域迁移），需人工确定路线后启动。

**关键状态**

- 正式训练完成 **144/144**；Validation 条件 **192/192**；Test 正式评价条件 **180/180**（一次性执行）。
- C2–C8 已完成；正式 FREEZE 已写入并获人工批准；Test 仅一次性执行，禁止重复推断。
- 各阶段产物：C1 `runs/LINE-C-C1-EXTRACT/`、C1-R1 `runs/LINE-C-C1-VERIFY-R1/`、C2 `runs/LINE-C-C2/`、C2-R1 `runs/LINE-C-C2-VERIFY-R1/`、C3/C4 `runs/LINE-C-C3-C4-ANALYSIS/`、C5 `runs/LINE-C-C5-ANALYSIS/`、C6 `runs/LINE-C-C6-ANALYSIS/`、C7-PRE `runs/LINE-C-C7-PRE/`、C7 `runs/LINE-C-C7-ANALYSIS/`、冻结候选 `runs/LINE-C-C7-FREEZE-CANDIDATE/`。

---

## 3. 当前数据策略

当前默认采用：

**QM9S 计算光谱作为主要训练数据。**

当前训练数据组织：

1. 光谱矩阵：`processed/qm9s/prepared/{ir,raman,uvvis}_float32.npy`（float32，可 mmap）。
2. 数据划分：`scaffold_split_80_10_10.npz`（train/val/test，scaffold 零重叠）。
3. 模态有效性：`modality_valid_masks.npz` 及分模态 valid split。
4. 监督标签：`functional_group_labels.npy`（129817×14，官能团多标签）。
5. 结构库：`processed/qm9s/structures/`（原子、键、官能团、环、共轭体系标注）。

当前不使用：

- Morgan fingerprint 不作为光谱模型的输入。
- QMe14S 数据。
- 大规模随机采样数据。

实验域数据（NIST、API-Raman）用于第三阶段的微调、验证与迁移分析，当前不进入 QM9S 训练。

GDB-9-Ex 保留为备用外部域/方法迁移数据集，当前不参与主线训练，不删除原始数据。

---

## 4. 数据真实性原则

数据真实性优先级高于数据规模。

必须遵守：

1. 不允许把 HTML 页面、错误页、免责声明页面、空页面保存为 `.jdx` 光谱文件。
2. 不允许生成占位光谱文件并计为成功。
3. 不允许为了提高成功率而降低数据真实性标准。
4. 不确定是否成功时，应按失败处理。
5. 宁可少采，也不能采集伪数据。
6. 所有失败样本必须记录原因。
7. 所有跳过样本必须记录原因。
8. 所有成功样本必须可追溯到原始数据源。

对于 `.jdx` 文件，必须满足：

1. 文件非空。
2. 文件不是 HTML。
3. 文件至少包含以下 JCAMP-DX 标记之一：

   - `##JCAMP-DX=`
   - `##TITLE=`
   - `##DATA TYPE=`

4. 如果内容包含 `<html`、`<!DOCTYPE html>`、`<body` 等 HTML 标记，应判定为失败。
5. HTML 页面只能保存为 `.html`，不能保存为 `.jdx`。

---

## 5. 采集脚本通用要求

所有采集脚本必须支持：

1. 断点续跑。
2. 日志记录。
3. 失败记录。
4. 跳过记录。
5. Ctrl+C 安全退出。
6. 重试机制。
7. 命令行参数。
8. 小样本测试。
9. 输出统计汇总。
10. 每处理一个样本后立即保存进度。

所有采集脚本必须避免：

1. 未校验即保存文件。
2. 未命中却记为成功。
3. 把空文件记为成功。
4. 把错误页面记为成功。
5. 大规模运行前没有小样本验证。
6. 页面结构异常时继续盲目重试。
7. 使用不可复现的手动操作作为默认流程。

---

## 6. 调试原则

对于任何采集脚本，如果出现以下情况：

- 成功率异常低；
- 大量 skipped；
- 命中数与成功数严重不匹配；
- 页面解析失败；
- 输出文件格式不可信；
- 运行时间异常；
- 网站返回空白页、错误页或免责声明页；

必须立即停止扩大运行。

正确流程是：

1. 保存失败样本。
2. 保存页面 HTML。
3. 保存截图。
4. 记录当前 URL、页面标题、页面类型。
5. 分析真实页面结构。
6. 修复解析逻辑。
7. 用少量样本重新测试。
8. 成功后再扩大到 100、1000 或更大规模。

禁止在原因未明时继续扩大运行。

---

## 7. NIST 当前规则

NIST 当前定位：**实验域数据，用于后续微调与测试。**

当前状态：

- NIST Round 1 采集已完成并归档（`archive/nist_round1_2026-07-14/`）。
- 覆盖唯一 CID 6534 个，保存真实光谱 7340 条（IR 6154、UV-Vis 1186、Raman 0）。
- `raw/nist/nist_metadata.csv` 已生成。

NIST 成功标准：

1. `.jdx` 文件通过 JCAMP-DX 标记校验。
2. 每个成功文件都有对应 metadata。
3. 失败和跳过均有明确原因。

NIST 禁止事项：

1. 不允许把 NIST 普通 HTML 页面保存成 `.jdx`。
2. 不允许把页面锚点误当作下载链接。
3. 不允许跳过校验直接保存。
4. 不允许清理旧伪 `.jdx` 文件，除非用户明确确认。

后续工作（进入第三阶段前）：

- 将 NIST `.jdx` 解析并重采样到与 QM9S 一致的统一网格。
- 用 master SMILES 计算官能团标签，作为实验域测试/微调集。

---

## 8. SDBS 当前规则

SDBS 当前已暂停，不作为数据源。

- 大规模随机测试中覆盖率和成功率极低。
- 当前不应继续扩大运行。

如果未来需要恢复 SDBS，必须：

1. 只针对少量已命中的 CAS 样本调试页面结构。
2. 能区分 disclaimer、home、search、result list、compound detail、zero hit、error。
3. 能识别真实 IR / Raman / UV-Vis 入口。
4. 不能把 0 hit 页面计为 result page。
5. 不能把占位文件计为成功。
6. 禁止直接跑 1000 或全量。

---

## 9. CAS 缓存规则

NIST 等数据源可能依赖 CAS。

应建立或复用共享缓存：

- `cache/cid_cas.csv`

建议字段：

- `cid`
- `cas`
- `source`
- `status`
- `updated_at`
- `message`

规则：

1. 已查询过的 CID 不应重复请求 PubChem。
2. 无 CAS 的 CID 也应缓存。
3. 查询失败和 CAS 不存在必须区分。
4. 缓存写入必须兼容 Windows。
5. 写入时应避免文件锁导致程序崩溃。
6. `os.replace` 失败时应自动重试。
7. 单个缓存写入失败不应导致整个采集任务崩溃。
8. 如果缓存被 Excel、VS Code 或其他进程占用，应记录错误并安全处理。

---

## 10. 项目目录说明

主要目录：

- `scripts/`  
  数据获取与准备脚本。

- `training/`  
  模型训练代码（模型、数据集、训练与汇总脚本）。

- `runs/`  
  训练实验与结果（指标、图表、Markdown 总结）。

- `master/`  
  分子索引表。默认保留在项目中。

- `raw/`  
  原始数据。默认不扫描，不提交 Git。

- `processed/`  
  处理后数据集（NPY 矩阵、split、结构库）。默认不扫描，不提交 Git。

- `paired/`  
  配对数据。当前为空。

- `metadata/`  
  数据检查记录与报告。

- `cache/`  
  缓存与断点。默认不扫描，不提交 Git。

- `logs/`  
  运行日志、失败日志。默认不扫描，不提交 Git。

- `archive/`  
  旧测试产物、历史输出。默认不扫描，不提交 Git。

重要文件：

- `AGENTS.md`  
  Agent 和开发者的项目规则。

- `TODO.md`  
  当前任务列表。

- `CHANGELOG.md`  
  项目修改记录。

- `README.md`  
  项目对外说明。

- `.gitignore`  
  Git 忽略规则。

- `.codexignore`  
  Codex 忽略规则。

---

## 11. 重要脚本说明

### 数据准备脚本

### `scripts/build_master_in_order.py`

用于按顺序从 PubChem 构建 compound master。

### `scripts/clean_master.py`

用于清洗 master，主要去除：

- 同位素记录
- 多组分记录

### `scripts/harvest_nist.py`

用于从 NIST WebBook 获取实验光谱数据。

当前定位：实验域数据来源，Round 1 已完成。

### `scripts/build_qm9s_manifest.py`

从 `raw/qm9s/qm9s.pt` 与光谱 CSV 构建 QM9S manifest（129817 个样本）。

### `scripts/prepare_qm9s_dataset.py`

将 IR、Raman、UV-Vis 光谱 CSV 转为 float32 NPY，完成质量检查，并生成 Bemis–Murcko scaffold split。

### `scripts/build_qm9s_valid_splits.py`

生成模态有效性 mask 与分模态有效 split。

### `scripts/qm9s_structure_tools.py`

建立 QM9S 结构库（原子、键、官能团、环、共轭体系标注），提供结构渲染命令。

### `scripts/prepare_functional_group_labels.py`

从结构库生成官能团多标签矩阵（129817×14）。

### `scripts/build_qm9s_uvvis_annotations.py`

按 UV 标注 schema v1.0 在 QM9S 结构上生成 UV 专属化学语义标注（builder v1.0.1，输出 58 二值 + 73 数值特征及统计/审计）。

### `scripts/prepare_uvspec15_labels.py`

从 UV 标注矩阵提取 UVSPEC15 标签集（15 个 UV 专属标签），生成 `uvspec15_labels.npy`（129817×15）与 provenance manifest。

### 训练脚本

### `training/models/spectrum_cnn1d.py`

可复用 1D-CNN 光谱 encoder（`SpectrumEncoder1D`）与结构特征训练头。

### `training/datasets/qm9s_spectrum_dataset.py`

QM9S 单模态光谱 Dataset（mmap 读取 NPY，支持归一化）。

### `training/train_ir_*.py`

IR 1D-CNN 训练脚本（每个随机种子一份脚本）。

### `training/train_raman_*.py`

Raman 1D-CNN 训练脚本（每个随机种子一份脚本）。

### `training/train_uvvis_*.py`

UV-Vis 1D-CNN 训练脚本（每个随机种子一份脚本）。

### `training/train_uvvis_uvspec15*.py`

UVSPEC15 单模态基线训练脚本（每个随机种子一份；Weighted BCE 变体单独脚本）。

### `training/diagnose_uvspec15_batchnorm*.py` / `training/save_uvspec15_bn_checkpoint.py` / `training/calibrate_uvspec15_bn_thresholds.py`

BN 诊断、BN 重校准模型保存与 BN 后阈值校准脚本。

### `training/calibrate_ir_original_thresholds.py` / `training/calibrate_ir_recalibrated_thresholds.py`

IR v1 的 Original 与 Recalibrated BN 阈值校准（参数化：`--loss {bce,wbce} --seed {42,123,2026}`），输出至 `runs/IR-THRESHOLD-CALIBRATION/` 与 `runs/IR-BN-THRESHOLD-CALIBRATION/`。

### `training/diagnose_ir_batchnorm_full.py` / `training/save_ir_bn_checkpoint.py` / `training/summarize_ir_ablation.py`

IR v1 的 Full BN 诊断、BN 重估 checkpoint 保存与 24 条件消融汇总（均只读源码 + 防覆盖 + 独立落盘）。

### `training/calibrate_ir_thresholds.py`（已废弃，仅弃用入口）

原单 Seed 阈值校准实现已迁至 `archive/2026-11-15/calibrate_ir_thresholds.py`；当前文件直接运行会立即以非零状态退出，不做任何计算。历史汇总脚本 `training/finalize_ir_results.py` 保留（IR-v1 第一阶段汇总）。

### Raman v1 后处理脚本（已完成，结果已归档）

`training/train_raman_weighted_seed123.py` / `train_raman_weighted_seed2026.py`（WBCE 补种子，含防覆盖保护）、`training/diagnose_raman_batchnorm_full.py`、`training/save_raman_bn_checkpoint.py`、`training/raman_numeric_audit.py`（数值审计判据与放行状态的单一来源）、`training/calibrate_raman_original_thresholds.py`、`training/calibrate_raman_recalibrated_thresholds.py`、`training/summarize_raman_ablation.py`、`training/diagnose_raman_validation_repro.py`（T1/T2 复现探测）、`training/verify_raman_bn_reproducibility.py`（非门控确定性复现路径）、`training/test_raman_bn_gate_policy.py` / `test_raman_bn_reload_integrity.py`（CPU 回归测试）。输出根目录依次为 `runs/RAMAN-BN-DIAGNOSTICS/`、`runs/RAMAN-BN-RECALIBRATED/`、`runs/RAMAN-THRESHOLD-CALIBRATION/`、`runs/RAMAN-BN-THRESHOLD-CALIBRATION/`、`runs/RAMAN-ABLATION-SUMMARY/`，另有数值审计记录目录 `runs/RAMAN-NUMERIC-AUDIT/`。

### 禁止直接执行（会覆盖既有冻结结果）

- `training/evaluate_raman_checkpoint.py`、`evaluate_raman_seed123_checkpoint.py`、`evaluate_raman_seed2026_checkpoint.py`、`evaluate_raman_weighted_checkpoint.py`：以 `"w"` 模式**原地重写**对应 run 目录的 `test_metrics.json` 与 `test_per_label_metrics.csv`。如需复核，请先把 checkpoint 复制到临时目录。
- `training/calibrate_raman_thresholds.py`、`training/finalize_raman_results.py`：已废弃，仅保留立即非零退出的弃用入口；实现见 `archive/2026-11-16/`。
- `training/calibrate_ir_thresholds.py`：已废弃，实现见 `archive/2026-11-15/`。

---

## 12. 工作方式

1. 先阅读 `AGENTS.md`、`TODO.md`、`CHANGELOG.md`，再读相关代码与冻结协议。
2. 先分析问题，给出最小修改方案；修改后先做小规模验证，再扩大规模。
3. 修改共享代码后必须实际执行相关回归测试（负向测试、架构验收、算法测试等），不得只读历史 PASS。
4. 训练脚本禁止跳过 sanity 测试直接全量训练。
5. 完整工作单元结束后集中同步主文档（见 §19），不做逐次任务的碎片化记录。
6. 遇到删除数据、覆盖原始数据、改变研究方向、大规模重构、新增重量级依赖或长时全量运行时，先向用户确认。
7. 输出中文总结；详细实验数据保存在 `runs/` 或 `docs/` 对应报告中，不复制进主文档。

---

## 13. 禁止默认扫描的目录和文件

除非用户明确要求，不要扫描或全文读取：

- `raw/`
- `processed/`
- `data/`
- `downloads/`
- `logs/`
- `cache/`
- `archive/`
- `runs/` 中的大文件
- 大型 `.csv`
- 大型 `.npy` / `.npz`
- 模型 checkpoint（`*.pt` / `*.pth`）
- 大量 `.html`
- 大量 `.jdx`
- 图片文件
- 压缩包
- `__pycache__/`
- `.venv/`
- Conda 环境目录

可以读取这些目录的文件列表，但不要批量读取文件内容。

---

## 14. Git 与归档规则

Git 中保留：

- 代码
- 配置
- 实验指标
- 图表
- Markdown 总结

Git 中不保存：

- `raw/` 大型数据
- `processed/` 大型数据
- `.npy` / `.npz`
- 模型 checkpoint（`*.pt` / `*.pth` / `*.ckpt`）
- 大型 master CSV
- 大型 inspection 文件
- `cache/`、`logs/`、`archive/`

`master/` 默认保留在项目中（当前 master CSV 由 `/master/*.csv` 忽略规则管理，按实际需要调整）。

未经用户明确批准，不得在 SpectraDB 工作区外创建永久文件或目录；阶段性备份统一放入 archive/YYYY-MM-DD/description/，不另建外部备份体系。

归档旧数据时：

1. 不删除文件。
2. 移动到 `archive/YYYY-MM-DD/description/`。
3. 更新 `.gitignore`。
4. 更新 `.codexignore`。
5. 输出移动清单。
6. 不移动 `master/`、`scripts/`、`README.md`、`AGENTS.md`、`TODO.md`、`CHANGELOG.md`。

---

## 15. 推荐测试流程

任何脚本修改后，默认测试顺序：

1. 静态检查。
2. 小样本测试（采集脚本前 10 个样本；训练脚本先 sanity 小规模）。
3. 检查输出文件真实性。
4. 检查日志。
5. 检查 checkpoint。
6. 汇总成功、失败、跳过数量。
7. 分析失败原因。
8. 决定是否扩大规模。

训练脚本禁止跳过 sanity 测试直接全量训练。

---

## 16. 当前最高优先级

1. **Line C 结项（当前）**：C0–C8 已完成并通过独立验收；等待人工确认最终归档与下一阶段路线；不得自行启动新训练。
2. **下一阶段（待人工确定）**：Line D 或外部域迁移；本轮不启动新训练。
科研约束（长期有效）：

- 正式实验必须与 best_single 比较；
- 不将 Positive OR 或 True Oracle 作为实际融合性能证据；
- 不以 Test 结果反向选择模型、阈值或配置；
- 不因结果不理想而擅自修改冻结研究设计；
- 不将 chemistry-aware routing 的性能优势表述为已成立结论；
- 不将 Gate 权重直接视为化学因果贡献；
- Line C 的 Validation 与 Test 结论均为 exploratory；Test 为一次性正式评价，不再重复。

---

## 17. 长期路线图

### 第一阶段：数据体系与单模态模型

目标：

- 建立 QM9S 多模态计算光谱数据。
- 建立分子结构库与结构标注。
- 建立 scaffold split。
- 训练 IR、Raman、UV-Vis 三个单模态 1D-CNN。
- 比较不同光谱模态对结构信息的表征能力。

### 第二阶段：多模态融合与完整结构推断

目标：

- UV-Vis 专属共轭/发色团化学语义监督（UV-specific labels）：标注 schema v1.0 FINAL 已冻结，builder v1.0.1 已完成全量标注与审计。
- UV-specific 单模态基线与 shared/specific 对照。
- IR、Raman、UV-Vis 化学证据分工的 chemistry-aware 融合。
- 综合官能团与关键结构特征。
- 完整分子结构候选推断与 Top-k 排序。
- 二维分子结构可视化。
- Woodward 等化学规则辅助验证和候选重排序。

完整结构推断的具体实现方式不写死，可概括为：

- candidate retrieval
- molecular graph generation
- SMILES / SELFIES generation
- retrieval + generation

### 第三阶段：实验域、开放集与可解释性

目标：

- NIST、API-Raman 实验数据微调与验证。
- calculated spectra → experimental spectra 迁移。
- 未知样品识别、开放集识别、置信度与拒识。
- XAI、光谱区域与结构片段对应。
- 最终结果界面与自然语言解释。

---

## 18. 完成任务后的默认行为

完成完整工作单元后：

1. 按自然日更新 `CHANGELOG.md`（当日只有一个日期区块）；
2. 同步 `TODO.md` 的任务状态；
3. 更新 `AGENTS.md`（仅当阶段状态、长期规范或关键约束变化）；
4. 更新 `README.md`（仅当科研里程碑或项目状态实质变化）；
5. 输出中文摘要、测试结果、失败原因与下一步建议。

纯只读调查默认不更新主文档。

---

## 19. 文档与历史记录维护规范

1. **CHANGELOG.md** 按自然日（UTC+8）维护：每个自然日只有一个 `## YYYY-MM-DD` 标题，
   使用 `### 完成内容` / `### 当前进度` / `### 下一步计划` 结构。
2. 当日区块允许持续增补与必要整理；自然日结束后视为历史记录，未经用户授权不得修改、删除、压缩或重排。
3. 历史事实勘误在**当前**日期区块注明原记录日期与修正内容，不改写旧日期区块。
4. 新日期只能追加到文件末尾；不设固定字数限制，但应简洁并保留重要结果与局限。
5. 每次修改前后执行最小化 diff，并验证此前历史日期区块逐字节不变
   （旧历史重建文件的 LF 规范化 Git blob SHA-1 必须保持 `417a6cbc…`）。
6. **AGENTS.md**：仅长期规范、项目方向、关键约束或阶段状态变化时更新，定点修改，不重复记录实验数据。
7. **TODO.md**：任务完成、取消、暂停或新增时更新；不保留重复待办，不把已完成工作列为待执行。
8. **README.md**：科研里程碑、主要结果或项目状态实质变化时更新；新成果写入对应研究小节，不追加到文件末尾。
9. 完整实验报告、逐项指标、CI、哈希与测试记录保存在 `runs/` 或 `docs/`，不复制进四份主文档。
10. 修改共享代码后必须实际执行相关回归测试，并在变更记录中登记结果。
11. 未经用户明确授权，不得执行 `git restore`、`git reset`、`git add`、`git commit`、`git push`。
