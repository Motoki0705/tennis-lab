"""Python counterpart of the Rust primitives, using the real unique_object hook."""

import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / ".agents/ops"))
from parent.state import unique_object  # noqa: E402


def best(repeats, f):
    result, value = float("inf"), None
    for _ in range(repeats):
        started = time.process_time()
        value = f()
        result = min(result, time.process_time() - started)
    return result, value


paths = sorted(Path(sys.argv[1]).iterdir())
repeats = 5
read_s, blobs = best(repeats, lambda: [p.read_bytes() for p in paths])
utf8_s, texts = best(repeats, lambda: [b.decode() for b in blobs])
parse_s, values = best(repeats, lambda: [json.loads(t, object_pairs_hook=unique_object) for t in texts])
plain_s, _ = best(repeats, lambda: [json.loads(t) for t in texts])
clone_s, copied = best(repeats, lambda: copy.deepcopy(values))
compare_s, equal = best(repeats, lambda: copied == values)
assert equal
largest = max(values, key=lambda v: len(json.dumps(v)))
serialize_s, encoded = best(repeats, lambda: json.dumps(largest, ensure_ascii=False, indent=2, sort_keys=True))
compact_s, _ = best(repeats, lambda: json.dumps(largest, ensure_ascii=False, sort_keys=True))
print(json.dumps({
    "records": len(paths), "total_bytes": sum(map(len, blobs)), "largest_bytes": len(encoded.encode()),
    "read_all_seconds": read_s, "utf8_all_seconds": utf8_s, "parse_all_seconds": parse_s,
    "parse_all_plain_seconds": plain_s, "clone_all_seconds": clone_s, "compare_all_seconds": compare_s,
    "serialize_largest_seconds": serialize_s, "serialize_largest_compact_seconds": compact_s, "repeats": repeats,
}))
