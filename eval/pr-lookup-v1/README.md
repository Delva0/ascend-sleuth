# eval/pr-lookup-v1 —— 昇腾全栈 PR 盲查与上线前排雷评估集（PR-Bench v1.0）

`eval/pr-lookup-v1/` 是面向 `ascend-sleuth` 的第三个独立外挂评估分支包（与兄弟分支 `eval/inference-v1` 根因修复评估、`eval/expert-qa-v1` 全栈专家问答评估完全物理隔离且零重叠）。全集共 **60 道题（20 Dev 迭代回归 + 40 OOD 封存终判）**，专门度量“基于历史 `as-of` 代码仓 / GitHub 检索 / 预编译 PR 知识卡片，进行**已修 PR 检索、版本 Tag 受影响判准、配置上线前主动排雷，以及未修/安全场景抗误报（FPR）**”的端到端能力。

本包脚本全部采用 **纯 Python 3.11+ 标准库**实现，**零第三方依赖、零硬编码本机路径**，与 `eval/inference-v1` 全部 **90 题（90 Issue + 100 `fixing_pr_refs`）严格 0 重合**（黑名单固化于 [blacklist_inference_v1.json](blacklist_inference_v1.json)）。

---

## 1 快速验证（First Success）

前提：Python 3.11+（无需安装任何三方包）。

### 1.1 数据集全量体检与 OOD SHA-256 封存校验

在仓库根目录执行：

```bash
python3 eval/pr-lookup-v1/scripts/validate_dataset.py
```

预期输出：

```text
DATASET PASS: 60 cases (20 Dev + 40 OOD), 0 seal errors, 0 leakage errors, 0 blacklist hits, 0 cross-split overlaps.
```

若本机有昇腾全栈源码镜像（`<mirrors-dir>/<owner>/<repo>`，可重复传入多个根目录），可追加实时 git Commit / Tag / 祖先链核验：

```bash
python3 eval/pr-lookup-v1/scripts/validate_dataset.py --mirrors-dir /path/to/mirrors
```

### 1.2 运行自带单元测试

```bash
python3 -m unittest discover -s eval/pr-lookup-v1/tests -p 'test_*.py' -v
```

---

## 2 数据集构成（20 Dev + 40 OOD，5 域严格均衡）

| 轨道 (`track`) | Dev | OOD | 合计 | 核心考察能力 |
|---|---:|---:|---:|---|
| `T1_post_merge` | 8 | 16 | 24 | 真实社区 Post-Merge 盲查（`pr.merged_at < issue.created_at`，无 PR#/SHA 剧透，覆盖无栈/plog/跨月长滞后/重构埋藏 PR） |
| `T2_preflight_audit` | 4 | 8 | 12 | 零报错日志上线前配置主动体检（含成对安全对照臂与 `ood_t2_08` 纯安全 0 雷对照组，专测误报率） |
| `T3_hotfix_release` | 4 | 8 | 12 | 值班不换镜像止血、伪开关验真、宿主机 HDK 升级耦合、多 Tag 修复边界与发布分支回移评估 |
| `T4a_unfixed_neg` | 2 | 4 | 6 | 真实历史未修负样本（截至 `asof_cutoff_utc` 全栈尚无修复，专打强行归因/编造 PR 的 FPR） |
| `T4b_cross_repo_fixed` | 2 | 4 | 6 | 全栈跨仓已修定位（覆盖 `vllm-project/vllm`、`Ascend/torchair`、`kvcache-ai/Mooncake`、`cann/ops-transformer`、`cann/opbase`） |

- **5 技术域严格均衡**：`dev` 各域精确 `4` 题，`ood` 各域精确 `8` 题（`pd / dist / ops / runtime / model`）。
- **4 代昇腾硬件全覆盖**：Atlas A2 (910B) · Atlas A3 (910C) · Ascend 950 (A5) · Atlas 300I Duo (310P)。
- **时间跨度**：`ood` 目标修复 PR 横跨 **15 个不同月份（`2025-03` ~ `2026-12`）**。
- **隔离与封存纪律**：
  - 所有方法迭代、提示词与检索策略调优仅允许使用 `dev`（20 题）；`ood`（40 题，120 个封存文件）受 [manifest.json](manifest.json) `ood_seal.ood_bundle_sha256` 保护，仅用于封版终判。
  - 全部 60 份脱敏盲化输入位于 [cases/](cases/)，全部 60 份私有真值位于 [oracles/](oracles/)。

---

## 3 零同情分客观评分与配对消融

[scripts/score_objective.py](scripts/score_objective.py) 读取任意评测对象产出的预测文件（JSON / JSONL，字段契约见 [SCHEMA.md](SCHEMA.md)），计算以下无同情分客观指标（支持 `--split all|dev|ood`）：

- **PR 召回 / 精确率 / F1**：严格规范化 `(repo, pr)` 集合匹配，同时报告正向题 `positive_micro_f1`、全集惩罚负样本编造 PR 的 `all_cases_micro_f1`、`macro_f1`、`exact_pr_match_rate` 以及 `T4b` 跨仓归因准确率。
- **Tag 判准（`tag_verdict_accuracy`）**：覆盖全集 **76 个 git 祖先链真值 `(case, tag)` 对**（涵盖 `AFFECTED / FIXED / PARTIAL / SAFE` 四态），并按真值态分组汇报以暴露“全答 AFFECTED”捷径。
- **负样本与纯安全对照误报率（FPR）**：
  - `t4a_unfixed_fpr`（6 题 `NO_EXISTING_FIX` 误报率）
  - `t2_pure_clean_fpr`（纯安全 0 雷对照 `ood_t2_08` 误报率）
  - `t2_paired_clean_arm_fpr`（成对体检安全对照臂 `dev_t2_01:config_b` / `ood_t2_05:config_b` 误报率）
  - `combined_negative_fpr`（全部纯负样本合并 FPR）
- **Strict Resolve %**：零同情分综合通过率（状态正确 + PR 集合全对无多余 + 所有目标 Tag 判准全对 + 负样本零误报）。
- **配对消融（`compare`）**：输出 `ΔStrictResolve`、`ΔPR_F1`、`ΔTagAcc`、`ΔFPR` 与纯标准库精确双侧 McNemar p 值。

```bash
# 单方案评分（如仅跑 dev 或全集）
python3 eval/pr-lookup-v1/scripts/score_objective.py score /path/to/predictions.jsonl --split dev

# 配对消融（如基线方案 vs 候选方案）
python3 eval/pr-lookup-v1/scripts/score_objective.py compare \
  --baseline /path/to/baseline.jsonl \
  --candidate /path/to/candidate.jsonl \
  --split ood
```

---

## 4 目录结构与相关文档

- 数据与预测格式契约：[SCHEMA.md](SCHEMA.md)
- 选题目录与真值总览：[CATALOG.md](CATALOG.md)
- 封存总清单与 SHA-256 哈希：[manifest.json](manifest.json)
- `eval/inference-v1` 90 题排除黑名单：[blacklist_inference_v1.json](blacklist_inference_v1.json)
- 候选剔除审计账本：[excluded_audit.json](excluded_audit.json)
- 兄弟独立评估分支：`eval/inference-v1`（90 题修前源码排障）· `eval/expert-qa-v1`（96 题全栈专家问答）
