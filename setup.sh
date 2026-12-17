#!/usr/bin/env bash
# Check the AX650 package (C++ binary + Python SDK + models).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ok=1
for f in models/config.json models/models.conf models/tono9.axmodel models/duo_i10.axmodel \
         models/assets/stft_320.f32 models/assets/stft_512.f32; do
  if [ -f "$ROOT/$f" ]; then echo "  ok  $f"; else echo " MISS $f"; ok=0; fi
done
[ -x "$ROOT/bin/fastenhancer_ax650" ] && echo "  ok  bin/fastenhancer_ax650" || { echo " MISS bin/fastenhancer_ax650"; ok=0; }
if python3 -c "import numpy" >/dev/null 2>&1; then echo "  ok  python numpy"; else echo " MISS python numpy"; ok=0; fi
if python3 -c "import axengine" >/dev/null 2>&1; then echo "  ok  python axengine"; else echo " WARN python axengine not importable (required for Python SDK only)"; fi
[ "$ok" = "1" ] || { echo "package incomplete"; exit 1; }
echo "OK: $ROOT"
echo "Quick test (C++, NPU3 default): bash run_ax650.sh samples/input_white_10db.wav out.wav tono9"
