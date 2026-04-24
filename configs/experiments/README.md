# Experiment Configs

这个目录放的是最终可直接运行的实验 YAML。

命名规则：

- `math_500_greedy_direct.yaml`
- `math_500_greedy_cot.yaml`
- `math_500_sc_n5_direct.yaml`
- `aime2024_sc_n15_cot.yaml`

每份实验配置都只做三件事：

1. 选数据集基座
2. 选 prompt 风格
3. 选生成策略

启动方式：

```bash
python main.py --config configs/experiments/math_500_sc_n9_cot.yaml
```

批量启动：

```bash
bash scripts/run_all_experiments.sh
```
