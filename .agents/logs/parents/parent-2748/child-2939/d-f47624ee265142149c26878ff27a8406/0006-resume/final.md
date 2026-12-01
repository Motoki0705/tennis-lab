正式レビューの5件を修正し、PR #2998 の本文を更新しました。実装 HEAD は `933ffe19f7c7a6e334e295c796959c95b40d9428`、記録ブランチの HEAD は `f45fe6721aa87a0635d2431fcf8e06af2a9f4964` です。 [PR #2998](https://github.com/Motoki0705/tennis-lab/pull/2998) · [比較記録](https://github.com/Motoki0705/tennis-lab/blob/f45fe6721aa87a0635d2431fcf8e06af2a9f4964/knowledge/runs/run-i2939-meiji-analytics-comparison/README.md)

| 指摘 | 対応と検証 |
| --- | --- |
| M0 打者の単独交換 | 共通47打球を評価。`player_04` の打球数は GT 入力固定で視覚→ルール8→7、Auto 入力固定でルール→視覚8→10。ペアの打球数は両方向で同じでした。`test_visual_hitter_exchange_moves_only_matched_test_shots` で検証しました。 |
| M1 observed の点照合 | C3 の時刻照合を再利用しました。69/69点が対応し、勝者29/69、終了原因27/58、得点後スコア候補の包含4/69は旧集計と一致しました。`test_observed_points_use_the_c3_reference_anchor` で単独の誤対応と複数候補を検証しました。 |
| M2 未分割入力 | 比較 CLI から削除し、C6 の試験区間は出典付きで別節に残しました。全長の CLI 評価は #2992 が扱います。`test_fixed_comparison_cli_rejects_unsegmented_context` で検証しました。 |
| M3 試合形式 | 4スコープの S3 人数を明示設定と照合します。`test_match_format_requires_s3_evidence_for_every_clip` と、実DBで片側1人に変更した行の拒否を確認しました。 |
| M4 下書き採用の根拠 | 716セルの出典6,536件を保存しました。うち2,049件に下書き単位IDがあります。`test_comparison_preserves_c1_adopted_draft_units_per_case` で検証しました。 |

M0〜M4 は `8b46f6fc8b268ebb6ac46327a55af58b3bf715e0` に含まれます。その後、CI が検出した比較 CLI のパス監査失敗を修正し、設定監査を再実行しました。

最新 HEAD で単体・境界485件（100.94秒）、PostgreSQL結合40件（76.22秒）、設定監査・契約77件、変更Pythonの pre-commit が通過しました。空DB再現は489.50秒で、完全JSONと公開成果物24ファイルがバイト一致し、`db check` の差分は0件でした。knowledge 検証は818ノードでエラー・警告0、再現参照667件で欠落0でした。

最新 HEAD の CI は確認時点で8件成功、8件実行中です。 [CI チェック](https://github.com/Motoki0705/tennis-lab/pull/2998/checks)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}