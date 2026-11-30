---
title: 別PRで互換表の対象が変わると、キャッシュが無効になり実ソースの固定テストも落ちることがある
summary: 別PRで互換表の対象ファイルが変わると表が適用されなくなる。実ソースの識別を固定するテストがある場合はマージ後のCIにも影響する。
applies_to: all
source: '2026-11-27 #1722 の PR #2613 のマージで main CI が失敗し、#2672（PR #2673）で回復した（親セッションの観察）'
created: 2026-11-27
last_verified: 2026-11-30
evidence: 2026-11-27の#2613のマージ後障害をsourceに記録。現行の_compatible_patchはafter不一致で表を適用しない。テストは表で再構成したソースを使うものと、実ソースの識別を固定するものがある。
citations:
- path: src/tennis_scene/pipeline/provenance/source_identity.py
  symbol: def _compatible_patch
- path: tests/integration/tennis_scene/test_fp32_cache_compatibility.py
  symbol: def test_multiview_integration_preserves_main_source_identity
- path: tests/integration/tennis_scene/test_fp32_cache_compatibility.py
  symbol: def test_live_tracking_reassignment_preserves_standard_recipe_code_sha256
---

2026-11-27の#2613では、PR CIの比較元に入っていなかった互換表と別PRの変更がマージ後に組み合わさり、main CIが失敗した。#2672（PR #2673）で回復した。

表の対象ファイルが `after` と一致しなければその表は適用されない。`test_multiview_integration_preserves_main_source_identity` は現在、`inventory.py` など対象ファイルの値を表の `after` で置いたレビュー済みの組み合わせを検査する。実ソースで識別を固定するテスト（例 `test_live_tracking_reassignment_preserves_standard_recipe_code_sha256`）は、該当する表が適用されなくなると失敗し得る。

別PRとの組み合わせを調べるときは、変更ファイルをmainの `*_cache_compatibility.json` と照合する。キャッシュの互換性を確認してから該当する `after` の更新を判断する。実ソースを固定するテストが無い場合も、表の不適用でキャッシュは無効になり得る。
