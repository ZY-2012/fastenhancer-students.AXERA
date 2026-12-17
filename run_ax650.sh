#!/usr/bin/env bash
# FastEnhancer AX650 runner. C++ by default; --python uses Python SDK.
#   bash run_ax650.sh input.wav output.wav [model] [--python] [--bench N] [--f32] [--npu1]
# Default: NPU3 model, model=tono9 (recommended).
# Models: tiny base small tono9 duo/i10 duo/rb50 duo/rc05 sala75 mix90 medium-speech-v9 rts dry
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN="${1:?input 48k mono wav}"
OUT="${2:?output wav}"
MODEL="${3:-tono9}"
shift 3 2>/dev/null || true
export LD_LIBRARY_PATH="/soc/lib:/opt/lib:${LD_LIBRARY_PATH:-}"

use_py=0
bench=1
fmt=s16
MODEL_DIR="$ROOT/models"
while [ $# -gt 0 ]; do
  case "$1" in
    --python) use_py=1; shift ;;
    --bench) bench="${2:-1}"; shift 2 ;;
    --f32) fmt=f32; shift ;;
    --npu1) MODEL_DIR="$ROOT/models/npu1"; shift ;;
    *) shift ;;
  esac
done

if [ "$use_py" = "1" ] || [ ! -x "$ROOT/bin/fastenhancer_ax650" ]; then
  exec python3 "$ROOT/python/demo.py" "$IN" "$OUT" --model "$MODEL" --models-dir "$MODEL_DIR" --bench "$bench"
fi
exec "$ROOT/bin/fastenhancer_ax650" --models-dir "$MODEL_DIR" --model "$MODEL" \
    --in "$IN" --out "$OUT" --format "$fmt" --bench "$bench"
