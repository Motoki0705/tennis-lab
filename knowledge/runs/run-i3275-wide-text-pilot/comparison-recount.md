# 初回比較の再集計手順

作業worktreeのルートで実行する。`comparison-metrics.json` に記録したSHA-256と、非公開版 `wide-3275-pilot/pilot-v1` の標本、判定、集計結果を照合する。

初回比較の採用標本を次の3通りで数える。各定義で欠陥が1節以上ある群を1件と数える。欠陥に当たる節がなく、未確認の節がある群を分母から除く。片側95% Clopper–Pearson上限は定義ごとに算出する。 [事前登録した計画](audit-plan.md) · [親の判断](https://github.com/Motoki0705/tennis-lab/issues/3275#issuecomment-7356836869)

- (a) 判定どおり。プレーとの関連不足を含め、実際の `major` 判定をすべて数える。
- (b) 事前登録の定義。権利・来歴、評価隔離、競技・言語、規則版・適用範囲、条件を歪める抽出、事実誤り、不要な個人識別情報の各理由を数える。
- (c) 親の追加分析。(b)の理由から不要な個人識別情報を除く。

再判定の一致は、独立再判定がある採用候補節のうち、両方の結果が `pass` または `major` だった節で数える。

```bash
.venv/bin/python - <<'PY'
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from src.tasks.event_vlm.domain_corpus.wide_audit import comparison_defect_counts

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

for layer, definitions in comparison_defect_counts(draw, primary).items():
    for name, stats in definitions.items():
        if name == "recorded" and any(
            result["layers"][layer][field] != value for field, value in stats.items()
        ):
            raise ValueError(f"recorded comparison differs: {layer}")
        defects, n = stats["major_groups"], stats["determinate"]
        upper = stats["major_upper_95"]
        bound = f"{upper:.2%}" if upper is not None else "—"
        print(f"{layer}\t{name}\t{defects}/{n}\t{bound}")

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
