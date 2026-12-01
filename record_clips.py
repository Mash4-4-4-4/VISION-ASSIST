"""Summarise latency_log.jsonl from app_instrumented.py:  python summarize_e2e.py path/to/latency_log.jsonl"""
import json, sys
from common import summarize
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf8")]
ok = [r for r in rows if not r["error"]]
print(f"{len(ok)} successful queries, {len(rows) - len(ok)} failed")
for k in ("silence_wait_ms", "stt_ms", "queue_wait_ms", "gemini_ms", "tts_start_ms", "total_ms"):
    print(f"{k:16s}", summarize([r[k] for r in ok if r[k] == r[k]]))
