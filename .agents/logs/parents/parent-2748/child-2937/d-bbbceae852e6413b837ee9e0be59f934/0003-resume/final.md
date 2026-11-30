正式レビューの major 5件を修正し、既存の ready PR 2本を更新しました。両方とも base は `main` です。

- 実装 `codex/parent-2748-issue-2937-primary`、HEAD `1a90df60f59e591e7d6ed1c67bdb46f4f45afcc9`。[PR #2970](https://github.com/Motoki0705/tennis-lab/pull/2970)
- 記録 `codex/parent-2748-issue-2937-record`、HEAD `c36031710345b216c9224d77a1c834e9c9654866`。ノード124・125と実行証拠を更新しました。[PR #2971](https://github.com/Motoki0705/tennis-lab/pull/2971)

1. **率の分母**　結果に依存する状態機械の判定を除外し、上下限または理由付きの算出不可にしました。GTなしの `test_auto_cli_accepts_unmodified_pipeline_sidecars_without_gt` で、旧実装が勝率100%を返した2点を使い、分母0、上下限 `[0, 1]`、除外した点のIDと理由を検証しました。
2. **保存根拠**　rule streamから接触のdigestを再計算し、補助接触の適格性、サーブ試行の保留理由、S3から解決したA/Bを照合します。`test_rule_inputs_reject_evidence_edits_that_change_statistics` で5種類の不一致を拒否しました。
3. **Hybrid**　勝者・終了原因・サーブ試行への `point_rule` 指定を受付時に拒否します。`test_hybrid_rejects_rule_point_facts_at_policy_selection` で3項目を検証しました。
4. **Meijiの設定例**　開幕サーブの位置 Y=+11.313 m に合わせて `team_a_court_side` を `1` に修正しました。READMEのJSONが再現設定と一致することを確認しました。
5. **全長の見積もり**　身体復元の重複を除き、3D候補と選手枠のCPU時間を別に計上しました。GPU計は旧29.21時間から、線形で **21.32〜22.54時間**、試合前後を含む保守的な外挿で **21.76〜23.01時間** になりました。身体復元は下端でも工程別上限1.95時間を超えるため、全長投入は見送りです。`test_extrapolation_separates_people_body_and_cpu_preprocessing` が通過し、外挿JSON 2件を再現しました。

Meiji v5のoracle・observedはともに69点で、1,686セルの値・状態・端点が一致しました。勝者側の判定は32/69で誤り0、終了原因のmacro F1は .589、サーブ結果は53/57正解でした。勝者側の判定率は参照ネットミスで14/20、無返球で5/16でした。経路別の判定率をノード124に記録しました。

| Auto集計 | 確定値 | 参考推定 | 上下限 | 算出不可 |
|---|---:|---:|---:|---:|
| C2基準 | 0 | 8 | 0 | 1,540 |
| C3初回レビュー | 0 | 110 | 0 | 1,576 |
| C3修正後、各境界 | 0 | 56 | 54 | 1,576 |

ローカル検証はanalytics単体377件・15.70秒、PostgreSQL 37件・96.66秒、境界検査48件・121.62秒、69クリップの再評価・監査155.28秒で成功しました。`db check`、Alembicの単一head `0006`、downgradeの原子的な拒否、Ruff・mypy・pre-commit、knowledge検査も確認しました。

兄弟向けの契約変更は、C4では統計版が `analytics_statistics.v9` になり、`point_rule` の点・サーブ試行に生成時の根拠とS3の対応の一致が必須になったことです。C6では外挿JSONが `version: 2` となり、後段の時間を範囲、CPU工程を別項目で返します。外挿CLIには `--ball-wall-seconds` を追加しました。

両PRのCI起動を確認しました。CIの完了、GPU試験の再実行、全長の処理時間は未確認です。窓release・共有コート・クロスクリップIDなどの追加費用は外挿に含めていません。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}