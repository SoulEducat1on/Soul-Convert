#!/bin/zsh

set -e

PROJECT_DIR="${0:A:h}"
cd "$PROJECT_DIR"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "首次运行：正在创建 Python 虚拟环境……"
  python3 -m venv .venv
fi

if ! .venv/bin/python -c "import numpy, PIL, PyQt6" >/dev/null 2>&1; then
  echo "正在安装项目依赖……"
  .venv/bin/python -m pip install -r requirements.txt
fi

exec .venv/bin/python main.py
