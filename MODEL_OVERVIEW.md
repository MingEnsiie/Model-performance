# Model Overview

一页看完本机 `ollama` 模型结构与当前基准结果。

## Model Structure

当前本机 `ollama list` 快照日期：`2026-04-08`，共 `11` 个模型。下表按 `ollama list` 当前输出顺序整理。

| 模型 | 家族 | 结构标签 | 本地体积 |
|---|---|---|---:|
| `gemma4:31b` | Gemma 4 | `31B` | 19 GB |
| `gemma4:e4b` | Gemma 4 | `E4B` | 9.6 GB |
| `gemma4:e2b` | Gemma 4 | `E2B` | 7.2 GB |
| `qwen3-coder-next:latest` | Qwen 3 Coder | `Next` | 51 GB |
| `qwen3.5:27b` | Qwen 3.5 | `27B` | 17 GB |
| `nemotron-cascade-2:30b` | Nemotron | `30B` | 24 GB |
| `qwen3.5:122b-a10b` | Qwen 3.5 | `122B / A10B` | 81 GB |
| `qwen3.5:35b-a3b-bf16` | Qwen 3.5 | `35B / A3B / BF16` | 71 GB |
| `nemotron-3-super:120b-a12b-q4_K_M` | Nemotron 3 | `120B / A12B / q4_K_M` | 86 GB |
| `qwen3.5:35b` | Qwen 3.5 | `35B` | 23 GB |
| `qwen3.5:9b` | Qwen 3.5 | `9B` | 6.6 GB |

说明：后续 benchmark 表保留的是已完成评测的历史结果，未必与当前本机已安装模型集合完全一致。

## C-Eval（中文，全量 120 题）

命令：

```bash
.venv/bin/python run_full_eval.py   # --timeout 600，逐模型顺序跑
```

按准确率降序排列：

| 模型 | 准确率 | tokens/s | TTFT(s) | 错误数 |
|---|:---:|---:|---:|---:|
| `qwen3.5:35b` | **90.83%** | 57.9 | 0.38 | 1 |
| `qwen3.5:35b-a3b-bf16` | 89.17% | 30.3 | 0.58 | 0 |
| `qwen3.5:122b-a10b` | 88.33% | 22.0 | 0.72 | 4 |
| `qwen3.5:9b` | 83.33% | 32.2 | 0.30 | 6 |
| `nemotron-3-super:120b-a12b-q4_K_M` | 79.17% | 20.1 | 0.79 | 0 |
| `nemotron-cascade-2:30b` | 77.50% | 66.3 | 0.32 | 1 |
| `nemotron-3-nano:latest` | 71.67% | 70.4 | 0.29 | 4 |

## English Benchmarks

### BFCL Simple（英文函数调用，抽样 20 题）

命令：

```bash
.venv/bin/python -m benchmark.cli --timeout 600 run --models qwen3-coder-next:latest qwen3.5:27b nemotron-cascade-2:30b qwen3.5:122b-a10b qwen3.5:35b-a3b-bf16 nemotron-3-super:120b-a12b-q4_K_M nemotron-3-nano:latest qwen3.5:35b qwen3.5:9b --benchmarks bfcl_simple --limit 20
```

按准确率降序排列：

| 模型 | 准确率 | tokens/s | TTFT(s) | 错误数 |
|---|:---:|---:|---:|---:|
| `qwen3.5:35b` | **85.00%** | 50.6 | 9.67 | 0 |
| `qwen3-coder-next:latest` | 80.00% | 39.5 | 12.60 | 0 |
| `qwen3.5:27b` | 80.00% | 9.4 | 11.48 | 0 |
| `nemotron-cascade-2:30b` | 80.00% | 62.3 | 7.48 | 0 |
| `qwen3.5:122b-a10b` | 80.00% | 20.3 | 22.98 | 0 |
| `nemotron-3-super:120b-a12b-q4_K_M` | 80.00% | 17.1 | 18.86 | 0 |
| `nemotron-3-nano:latest` | 80.00% | 59.1 | 7.85 | 1 |
| `qwen3.5:35b-a3b-bf16` | 75.00% | 24.5 | 20.03 | 1 |
| `qwen3.5:9b` | 70.00% | 27.8 | 6.63 | 2 |

说明：`llava:7b` 在 BFCL 的 `/api/chat` tool-calling 上直接返回 `400 Bad Request`，已判定为不支持此测试形态，故跳过。

### HumanEval（英文代码，全量 164 题）

命令：

```bash
.venv/bin/python run_full_eval.py
```

按准确率降序排列：

| 模型 | 准确率 | tokens/s | TTFT(s) | 错误数 |
|---|:---:|---:|---:|---:|
| `qwen3.5:35b` | **97.56%** | 56.1 | 0.47 | 0 |
| `qwen3.5:35b-a3b-bf16` | 95.73% | 28.3 | 0.62 | 1 |
| `qwen3.5:122b-a10b` | 95.12% | 21.6 | 0.84 | 2 |
| `qwen3.5:9b` | 92.68% | 33.0 | 0.30 | 1 |
| `nemotron-3-nano:latest` | 77.44% | 66.7 | 0.32 | 0 |
| `nemotron-cascade-2:30b` | 53.05% | 66.6 | 0.32 | 0 |
| `qwen3.5:0.8b-bf16` | 0.00% | 0.0 | 0.00 | 164 |

### GSM8K（英文数学）

当前还没有全量结果写入概览；原先 `limit=1` 的小样本结果已不再保留在这里，避免和 HumanEval 全量结果混在一起造成误读。

## TODO

- [ ] **CMMLU 全量**（11917 题）— 预估数天，需评估必要性或抽样
- [ ] **GSM8K 全量**（1319 题）— 预估 15–88 小时
- [x] **HumanEval 全量**（164 题）

## Quick Read

- **中文 C-Eval**：Qwen 系整体领先，`qwen3.5:35b`（23GB）以 90.83% 最高，性价比最佳
- **Nemotron 系**：`super:120b`（79%）和 `cascade-2:30b`（77.5%）与参数量不匹配，中文能力弱于同体积 Qwen
- **速度**：`nemotron-3-nano`（70 tok/s）和 `nemotron-cascade-2`（66 tok/s）最快，但准确率偏低
- **英文函数调用 BFCL**：`qwen3.5:35b` 在 20 题抽样上最高（85%），第一梯队包括 `qwen3-coder-next:latest`、`qwen3.5:27b`、`qwen3.5:122b-a10b` 与 Nemotron 多个型号（均为 80%）
- **英文代码 HumanEval**：Qwen 系显著领先，`qwen3.5:35b` 达到 97.56%，`qwen3.5:9b` 也有 92.68%，表现明显强于 Nemotron
- **TTFT**：除旧的小样本英语测试外，当前全量 C-Eval / HumanEval 的首 token 基本都在 1s 内
