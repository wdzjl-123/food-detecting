"""基于 YAML 配置启动 SAM2 + LoRA 食物分割训练的便捷脚本。"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import yaml

from SAM2_LoRA_LightSeg import parse_args, run


def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在：{path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件需要是字典格式，当前类型：{type(data)}")
    return data


def config_dict_to_cli_args(config: Dict[str, Any]) -> List[str]:
    args: List[str] = []
    for key, value in config.items():
        flag = f"--{key}"
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                args.append(flag)
        elif isinstance(value, (list, tuple)):
            if not value:
                continue
            args.append(flag)
            args.extend(str(item) for item in value)
        else:
            args.append(flag)
            args.append(str(value))
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 YAML 配置启动 SAM2 LoRA 食物分割训练。")
    parser.add_argument("--config", required=True, help="配置文件路径（YAML）。")
    parser.add_argument(
        "overrides",
        nargs=argparse.REMAINDER,
        help="可选的命令行覆盖项，例如：-- --epochs 30 --lr 1e-4",
    )
    cli_args = parser.parse_args()

    config_path = Path(cli_args.config)
    config = load_config(config_path)
    base_argv = config_dict_to_cli_args(config)

    overrides = [token for token in cli_args.overrides if token != "--"]
    full_argv = base_argv + overrides

    training_args = parse_args(full_argv)
    summary = run(training_args)

    stopped_epoch = summary.get("stopped_epoch")
    if stopped_epoch is not None:
        print(
            f"训练结束（第 {stopped_epoch} 轮触发早停），最优 epoch = {summary['best_epoch']}, "
            f"输出目录：{summary['output_dir']}"
        )
    else:
        print(
            f"训练结束，最优 epoch = {summary['best_epoch']}, "
            f"输出目录：{summary['output_dir']}"
        )


if __name__ == "__main__":
    main()
