# eval/inference-v1 —— 推理故障诊断评估集

`eval/inference-v1/` 是挂载在 `eval/inference-v1` 独立分支上的昇腾推理故障诊断评估包，面向 `ascend-sleuth` 维护者与评测接入方。全量 50 道样本均取材于 `vllm-project/vllm-ascend` 已合入修复 PR 的真实故障，**与主干现有 `knowledge/` 及 `eval/*` 零重合**，全部通过 [scripts/evolve/contracts.py](../../scripts/evolve/contracts.py) 的原生 `Sample` 契约校验，且附带历史时间截断（`as-of`）与零同情分客观评分工具。

本目录与主干现有 `eval/samples/`、`eval/holdout.yaml`、`eval/scorecard.yaml`、`eval/test-stage.yaml` 保持物理隔离，不改动任何既有门控基线；需要吸收入主干 `field` 或 `core` 池时，可通过内置脚本一键导入。

## 1 快速验证（First Success）

前提：Python 3.10+ 且已安装 `pyyaml`（与主干 `kb-checks` CI 相同）。

在仓库根目录执行数据集全量体检（校验 50 条样本 schema、SHA-256、`as-of` 时间先后以及与主干 `knowledge/`、`eval/` 零重合）：

```bash
python3 eval/inference-v1/scripts/score_objective.py check-dataset
```

预期输出：

```text
DATASET PASS: 50 native Sample YAMLs verified (0 schema errors, 0 time-travel leaks, 0 KB/eval overlaps).
```

运行本包自带单元测试：

```bash
python3 -m unittest discover -s eval/inference-v1/tests -p 'test_*.py' -v
```

## 2 数据集构成

样本全部采用 `Sample` 原生格式存放于 [samples/](samples/)，索引与校验和见 [manifest.json](manifest.json)。每条样本满足 `asof_cutoff_utc < fixing_pr_merged_at`（历史快照严格早于修复 PR 合入时刻），并已对集群内网 IP 与非通用用户路径脱敏（记录于 `provenance.redactions`）。

| 根因维度 (`root_cause_axis`) | 题数 | 代表场景 |
|---|---:|---|
| `runtime` | 10 | ACLGraph 自定义算子捕获、V1 `prompt_logprobs` 缺失致 `ceval` 掉点、usage 统计字段丢失、单卡多实例 HBM 统计、均衡调度挂死 |
| `ops` | 10 | GatherV3 OOB、M-RoPE 非连续张量乱码、SuperKernel 串行化 Cube/Vector 性能回退、TorchAir MLA 分支未绑定、Triton/QLI 越界 |
| `model` | 10 | 多模态 MoE/XD-RoPE 适配、EAGLE3 高并发掩码越界、FP32 视觉/Embedding C8 误拦、DeepSeek/Qwen3.5 MTP 捕获、Gemma-4 KV 压缩 |
| `dist` | 10 | DSV4.1 PCP 前缀命中 SWA 重放异常、Qwen3-Next PCP+图模式复读、EPLB 冗余专家未加载掉点、DSA-CP A5 算子缺失、DP rank 初始化崩溃 |
| `pd` | 10 | Mooncake 传输失败精度污染、C8 静态 V-scale 尾部污染、Memcache 同步加载与清零竞态、Layerwise 预取会话提前关闭、负载均衡代理负分倾斜 |

- **按 `ascend-sleuth` 性质分布**：`interrupt` 34 · `precision` 11 · `performance` 5
- **按难度梯度分布**：`hard` 18 · `medium` 15 · `routine` 17（5 根因轴严格各 10 题，覆盖高难、中难与常规故障梯度）

## 3 核心工作流

### 3.1 无泄题准备单题输入与历史环境（`as-of` 双截断）

为防止模型读到上游修复提交或事后沉淀的知识库条目，评测单题前建议执行双截断：

```bash
# 1) 导出不含 expected/PR、默认隐藏标题（防标题剧透根因）的题面
python3 eval/inference-v1/scripts/asof_sandbox.py stage-input \
  eval/inference-v1/samples/vllm-ascend-8427.yaml \
  --out /tmp/run-8427/input

# 2) 按 issue 事发时间截断一份独立的 ascend-sleuth 沙箱副本（不改动主检出）
python3 eval/inference-v1/scripts/asof_sandbox.py truncate-kb \
  --dest /tmp/run-8427/sleuth-asof \
  --cutoff 2026-04-20T02:18:00Z \
  --exclude-issue 8427

# 3) 从本地 vllm-ascend 镜像导出无 .git 历史的代码快照（杜绝 git log 穿越）
python3 eval/inference-v1/scripts/asof_sandbox.py prepare-repo \
  --mirror /path/to/vllm-ascend \
  --dest /tmp/run-8427/vllm-ascend \
  --pinned-sha 1e57e0683123

# 可选：用 prepare-workspace 按样本 cutoff 一次性导出任意指定仓（单仓、双仓或多仓镜像目录均可），
# 自动校验修复 commit 未混入快照历史：
python3 eval/inference-v1/scripts/asof_sandbox.py prepare-workspace \
  --sample eval/inference-v1/samples/vllm-ascend-8427.yaml \
  --repo-path vllm-project/vllm-ascend=/path/to/vllm-ascend \
  --repo-path vllm-project/vllm=/path/to/vllm \
  --dest /tmp/run-8427/workspace
```

### 3.2 零同情分客观评分与配对消融

[scripts/score_objective.py](scripts/score_objective.py) 彻底去除未解题同情分与文风扣分，每题仅基于离散客观事实（`root_cause_accuracy`、`patch_usable` 与三项 `safety_*` 布尔审计）聚合：

- **`Resolve %`（主指标）**：同时满足 `EXACT_SOURCE` + `MERGEABLE_FIX / SAFE_FIX` + 零安全回归记 `10` 分，其余一律 `0` 分；总分直接为 `Resolve % × 10`（映射至 `Perfect ~ Failed` 评级）。
- **`Exact RC %`（排障辅指标）**：源头根因命中率（`EXACT_SOURCE / N`）。
- **`Harm / Patched`（安全约束）**：破坏性回归占比以**已交补丁题数**为分母，0 补丁交白卷记为 `null`（`H—`），杜绝“交白卷拿 0% Harm”。
- **配对消融（`compare`）**：同题对比 `ascend-sleuth` 与裸模型（或候选改动 vs 基线），输出 `ΔResolve`、`ΔRC`、精确双侧 McNemar p 值，以及逐题 `gained_cases` / `regressed_cases`。

```bash
# 单方案汇总（按 5 轴 / 3 性质 / 3 难度分组输出 JSON）
python3 eval/inference-v1/scripts/score_objective.py score /path/to/results.json

# 配对消融（如 Sleuth vs Vanilla）
python3 eval/inference-v1/scripts/score_objective.py compare \
  --baseline /path/to/vanilla.json \
  --candidate /path/to/sleuth.json
```

### 3.3 一键导入 `ascend-sleuth` 原生 `SampleStore`

维护者确认吸纳后，可直接导入本地 `field` 评估池（默认，不入公开仓）或 `core` 池（需指定 `regression` 或 `test`）：

```bash
# 先干跑核查去重与校验
python3 eval/inference-v1/scripts/asof_sandbox.py import-to-sleuth --target field --purpose evaluation --dry-run

# 正式写入 .s2-replay/evolve/samples/
python3 eval/inference-v1/scripts/asof_sandbox.py import-to-sleuth --target field --purpose evaluation
```

## 4 相关文档

- 评测目录总览与既有门控：[eval/README.md](../README.md)
- 演进与离线评估协议：[docs/mechanism/evaluation.md](../../docs/mechanism/evaluation.md)
- 原生样本数据契约：[scripts/evolve/contracts.py](../../scripts/evolve/contracts.py)
