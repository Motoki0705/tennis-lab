PR #3676（子Issue #3664）の第1回正式レビュー（run `parent-3538-acfaecc559f84367b45e537b6ccc0e95`）で major 指摘が4件ありました。いずれも妥当な指摘のため、以下4件をすべて修正し、テスト・ローカル実V6 DBでの前後比較の再確認・prepush・push まで完了してください。

### 修正項目（4件）

1. **実用着地判定が、競合や判定領域違いで保留した着地を採用する**
   - `shot_outcomes.py:49` の `practical_landing` が保留理由を2種類しか見ておらず、他の保留理由が付いた `reference_line_call` を採用してしまっている。
   - 既存の `test_geometry_first_serve_holds_when_second_opportunity_is_confirmed` と同じ入力では、確定した第2サーブと矛盾する第1サーブの `in` が `landing.practicalCall` で `in` になってしまい、コート画面のイン絞り込みや深さ集計に入る。
   - また `test_geometry_reference_preserves_unresolved_landing_cases` のラリー球をサービスボックスで判定したケースで、`statistics.py:1366` の実用経路が `geometry_line_call_region_unverified` を越えて `out_long` を数えてしまう。
   - 修正: 代表着地（実用着地）を採用する条件に「判定領域の整合」と「既知の競合がないこと」を含め、境界不確かさや推定着地由来の保留だけを実用採用する形に整理してください。既存の単体テストケースで実用値と厳格値の両方を検証してください。

2. **推定着地だけで成立するコースの指標セルが生成されない**
   - `statistics.py:1237` は実用集計で推定着地・代表着地を `landing_course` に割り当てる一方、`_filters`（同1633行）はコース候補を厳格な `_shot_bins` からしか列挙していない。
   - 観測着地がすべてストレートで、推定着地からだけクロスが得られる試合では、クロス条件のアウト率・幾何アウト率・得点率が生成されず API に届かない。
   - 修正: 実用割当とセル列挙で同じコース定義（実用側の着地コースも含む候補集合）を使い、既存の着地集計の単体テストに「実用側だけに現れるコースで分子・分母を返す」ケースを追加してください。

3. **サーブの主要指標に推定着地を使う集計経路がない**
   - `statistics.py:746` の `serve.first_in_rate` が既存のサーブ結果か観測着地による判定に依存しており、第1サーブと分かっていて結果未記録・サービスボックスへの推定着地がある場合も実用値の分母に入らない。
   - また `[local path]` の `serve.course_share` は `serve_analysis.py:217` で推定着地を保留し、`statistics.py:1964` でも同じ母集団を実用値に使っている。
   - 修正: サーブの番号・領域・競合の条件を維持した実用集計を `serve.first_in_rate` と `[local path]` の `serve.course_share` に接続してください（1の条件と一貫させること）。既存のサーブ単体テストと API 結合テストで厳格値と実用値の差を検証してください。

4. **まとめの失点内訳が確定限定の旧集計を主表示に使い続ける**
   - まとめ画面の「どうやって失点したか」は `match.pointEndings` を描画しているが、`matches.py:566` の `_confirmed_loss` が推定勝者を除外し、`:592` の `_point_endings` がその結果だけを集計している。
   - そのため analytics が推定勝敗を含む `point.terminal_cause_count` の実用値を生成しても、まとめのグラフには届かず、勝者が推定の点だけだと棒グラフがすべて `null` になる。
   - 修正: `match.pointEndings` の主表示に analytics の実用集計（推定勝敗を含む実用値）を接続し、確定限定の件数と採用根拠は詳細（折りたたみ等）から参照できるようにしてください。既存の API 照合テストに、推定勝敗を含む1点で確定値と実用値の差が出るケースを追加してください。

### 完了条件
- 上記4件の修正とテスト追加（Python / frontend / E2E）。
- ローカル実 V6 DB での前後比較（全セル・shot/zone・serve・まとめ失点内訳）を再計測し、`final.md` に記載すること。
- lint / typecheck / テスト / prepush が通った状態で `codex/parent-3538-issue-3664-primary` に push し、新しい HEAD SHA と検証結果を報告すること。
