# C2F-Text-Self-Consistency

一个独立于 `C2F-Vision-Self-Consistency` 的 text-only 实验项目，用来测试 self-consistency 在纯文本数学问答上的直接收益。

当前默认实验矩阵：

- 数据集：`math-500`、`aime2024`、`aime2025`
- 方法：`greedy`、`self-consistency (n=5/9/15/25)`
- prompt：`direct answer + boxed`、`chain-of-thought + boxed`
- 模型：`/data0/modelscope/models/Qwen3-4B-Instruct-2507`

## 项目结构

```text
.
├── configs/
│   ├── default_config.yaml
│   ├── dataset_sources.yaml
│   ├── datasets/
│   ├── prompts/
│   ├── strategies/
│   └── experiments/
├── scripts/
│   ├── download_datasets.py
│   ├── aggregate_results.py
│   ├── run_all_experiments.sh
│   ├── run_full_matrix_multi_gpu.sh
│   ├── launch_background.sh
│   └── check_background.sh
├── src/
├── main.py
└── requirements.txt
```

## 运行顺序

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载并标准化本地数据

下载全部：

```bash
python scripts/download_datasets.py --dataset all
```

只下载一个：

```bash
python scripts/download_datasets.py --dataset math-500
```

脚本会做两件事：

- 把原始 Hugging Face 数据集下载到 `data/raw/...`
- 把实验统一读取的规范 JSONL 写到 `data/processed/.../test.jsonl`

### 3. 运行单个实验

```bash
python main.py --config configs/experiments/math_500_sc_n9_cot.yaml
```

### 4. 批量运行全部实验

```bash
bash scripts/run_all_experiments.sh
```

如果只想跑某一类配置，可以用：

```bash
RUN_PATTERN='math_500_*.yaml' bash scripts/run_all_experiments.sh
```

默认会跳过 `smoke` 配置。如果你有多张 GPU，推荐直接用多卡编排脚本：

```bash
bash scripts/run_full_matrix_multi_gpu.sh
```

常用参数：

```bash
GPU_IDS='0,1,4,5,6,7' bash scripts/run_full_matrix_multi_gpu.sh
RUN_PATTERN='aime2024_*.yaml' bash scripts/run_full_matrix_multi_gpu.sh
DRY_RUN=1 bash scripts/run_full_matrix_multi_gpu.sh
```

如果你希望直接在后台启动，推荐用这个更短的入口：

```bash
bash scripts/launch_background.sh
```

常用例子：

```bash
GPU_IDS='0,1,4,5,6,7' bash scripts/launch_background.sh
RUN_PATTERN='math_500_*.yaml' bash scripts/launch_background.sh
DRY_RUN=1 bash scripts/launch_background.sh
```

查看最近一次后台实验是否还在运行、以及当前进度：

```bash
bash scripts/check_background.sh
```

查看指定 `run_tag`：

```bash
bash scripts/check_background.sh full_matrix_bg_20260324_171949
```

## 结果保存

每个 run 默认会落到：

```text
outputs/<dataset>/<run_name>/
```

其中包含：

- `predictions.jsonl`
- `summary_metrics.json`
- `effective_config.yaml`

项目级汇总会自动更新到：

- `outputs/summary/summary.json`
- `outputs/summary/summary.csv`

## 当前实现约定

- `greedy` 在这个项目里按“单次生成 baseline”处理，仍沿用你给定的官方推荐采样参数，而不是强制 `do_sample=false`
- `self-consistency` 使用更高一些的多样性参数：`temperature=0.9`、`top_p=0.95`、`top_k=40`、`presence_penalty=1.5`
- 数学题统一要求最终答案落在 `\boxed{}` 中
- 评测优先做 boxed/anchor 抽取，再做规范化与等价判断

## 风险提示

- `math-500` 的严格数学等价判定很难只靠轻量规则完全覆盖，当前实现已经加了字符串、数值、部分 SymPy/LaTeX 等价兜底，但如果你要做正式论文级结果，仍建议再对齐一遍更强的数学 scorer
- `scripts/download_datasets.py` 里默认数据源是当前比较常见的 Hugging Face 版本；如果你后面想换成本地私有镜像，只需要改 `configs/dataset_sources.yaml`
