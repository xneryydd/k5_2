#!/bin/zsh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [[ ! -x ".venv/bin/python" ]]; then
  echo "未找到虚拟环境，请先执行：python3 -m venv .venv"
  exit 1
fi

MPLCONFIGDIR="/private/tmp/software-practice-rps-matplotlib" \
XDG_CACHE_HOME="/private/tmp/software-practice-rps-cache" \
PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python src/train_rps.py "$@"
