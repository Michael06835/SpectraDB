"""C-1 lock worker（供并发测试以子进程调用）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.line_c import c8_authorization as A  # noqa: E402

try:
    A.claim_execution(Path(sys.argv[1]), {"identity": "LINE-C-C8"})
    print("ok")
except Exception:  # noqa: BLE001
    print("rejected")
