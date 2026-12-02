# 初回比較の再集計手順

作業worktreeのルートで実行する。`comparison-metrics.json` に記録したSHA-256と、非公開版 `wide-3275-pilot/pilot-v1` の標本、判定、集計結果を照合する。

4層の初回比較標本で、初回判定の `major` から `irrelevant_to_play` と `unnecessary_identifiers` を除く。残った理由を1節以上に持つ原資料群を1件と数える。判定可能群の分母と片側95% Clopper–Pearson上限の算出方法は初回比較と共通とする。再判定の一致は、独立再判定がある採用候補節のうち、両方の結果が `pass` または `major` だった節で数える。 [事前登録した計画](audit-plan.md) · [親の判断](https://github.com/Motoki0705/tennis-lab/issues/3275#issuecomment-7356836869)

```bash
.venv/bin/python - <<'PY'
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from src.tasks.event_vlm.domain_corpus.wide_audit import STRATA, upper_bound

evidence = Path("knowledge/runs/run-i3275-wide-text-pilot/comparison-metrics.json")
pins = json.loads(evidence.read_bytes())["reproduced"]
stage = Path("data/tennis_domain_corpus/.private/wide-3275-pilot/pilot-v1")
review = stage / "review-comparison"


def read_pinned(path, key):
    data = path.read_bytes()
    if sha256(data).hexdigest() != pins[key]:
        raise ValueError(f"SHA-256 differs: {path}")
    return json.loads(data)


draw = read_pinned(stage / "audit-comparison-draw.json", "draw_sha256")
result = read_pinned(review / "review-result.json", "review_result_sha256")
judgments = read_pinned(review / "judgments.json", "judgments_sha256")
primary, recheck = judgments["primary"], judgments["recheck"]
omitted = {"irrelevant_to_play", "unnecessary_identifiers"}

for layer in STRATA:
    sample = draw["layers"][layer]
    candidates = sample["sections"]["candidate"]
    defects = sum(
        any(
            primary[section]["outcome"] == "major"
            and bool(set(primary[section]["findings"]) - omitted)
            for section in candidates[group]
        )
        for group in sample["comparison_groups"]
    )
    n = result["layers"][layer]["determinate"]
    upper = upper_bound(defects, n)
    print(f"{layer}\t{defects}/{n}\t{upper:.2%}")

candidate_sections = {
    section
    for layer in draw["layers"].values()
    for group in layer["sections"]["candidate"].values()
    for section in group
}
pairs = Counter(
    (primary[section]["outcome"], second["outcome"])
    for section, second in recheck.items()
    if section in candidate_sections
)
decided = {pair: count for pair, count in pairs.items() if set(pair) <= {"pass", "major"}}
n = sum(decided.values())
agree = sum(count for (first, second), count in decided.items() if first == second)
print(f"candidate sections with an unconfirmed result\t{sum(pairs.values()) - n}")
print(f"candidate section agreement\t{agree}/{n}\t{agree / n:.2%}")
for (first, second), count in sorted(pairs.items()):
    print(f"{first} -> {second}\t{count}")
PY
```
