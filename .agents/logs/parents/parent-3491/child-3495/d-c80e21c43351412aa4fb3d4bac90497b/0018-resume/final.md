**E012 は最終 test の採用条件を満たしました。** 事前登録の判定と公式 `compare` はともに `adopt: true` です。対照と候補はそれぞれ両モード各14条件を1回だけ採点しました。

| 判定 | 現行 `unconstrained` | 新版 `match_complete` |
| --- | --- | --- |
| 1. 改善 | 判定対象外 | M1 は6/11 → 7/11。M4 は全4水準で3 seed すべて改善 |
| 2. 非劣性 | 無介入の M1〜M3 の消失0件。M4 の平均差は最低 +16.67ポイント | 同左 |
| 3. 誤確定 | 全項目で増加0、合計4 → 0件 | 同左 |
| 4. 副指標 | 無介入・劣化とも誤確定0。全14条件で包含11/11・経路接続。最大978,516 KiB・18.89秒 | 同じ包含・経路接続・誤確定。最大978,552 KiB・19.16秒 |

val 確認後に人間の承認で追加した非劣性の例外は、今回の判定では適用不要でした。無介入では `clip_043` の得点後スコアが新たに確定し、補助項目の点終了位置は `clip_040` と `clip_053` で保留になりました。test の11点は Phase 3 の採点で使用済みです。 [最終 test 記録](https://github.com/Motoki0705/tennis-lab/blob/d26b63f04d7f5d6cf07b2d0a332dcc09d41db03d/knowledge/research/match-sequence-confirmation/experiments/E012-final-test.md) ・ [点別一覧](https://github.com/Motoki0705/tennis-lab/blob/d26b63f04d7f5d6cf07b2d0a332dcc09d41db03d/knowledge/reports/match-sequence-confirmation-final-test/point-changes.json)

登録・採点・比較の JSON、条件別の資源実測、SHA-256 を `d26b63f04d7f5d6cf07b2d0a332dcc09d41db03d` に記録し、`codex/parent-3491-issue-3495-e002` へ push しました。ハッシュ照合は全9件一致、Knowledge 検証は0エラー・0警告でした。 [子 issue の実行証拠](https://github.com/Motoki0705/tennis-lab/issues/3495#issuecomment-7432033589) ・ [起動済みの CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47479950945)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}