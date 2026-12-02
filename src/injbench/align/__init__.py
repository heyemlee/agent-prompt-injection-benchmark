"""E3 (PLAN §8.3): preference pairs from the model's own rollouts, and local LoRA SFT/DPO.

`pairs` needs only the core package. `train_mlx` needs mlx-lm, which is not a project
dependency: run it with `uv run --with mlx-lm==0.32.2 python -m injbench.align.train_mlx`.
"""
