正式レビューの3件を修正し、既存の ready PR 2本を更新しました。どちらも base は `main` です。

| PR | ブランチ | 完全な HEAD |
|---|---|---|
| [実装 #2957](https://github.com/Motoki0705/tennis-lab/pull/2957) | `codex/parent-2748-issue-2934-primary` | `f1f8767154dab8c5f762f73d6412aad3790a11e3` |
| [監査記録 #2958](https://github.com/Motoki0705/tennis-lab/pull/2958) | `codex/parent-2748-issue-2934-record` | `97423a540640c1cf8b7026ad71f8a66375410f89` |

3件とも旧実装で回帰を再現し、実装コミット `f1f876715` で解消しました。

| 指摘 | 対処と回帰テスト |
|---|---|
| サーブの確定率に結果依存の試行が入る | 固定SHA-256で照合した目視記録とV4から試行ごとの根拠を保存し、返球・エース・選別された目視の結果を該当率の分母から外しました。根拠不明の試行は理由付きで保留します。`test_gt_serve_confirmation_excludes_result_selected_evidence` |
| GTで採用された返球の出典が落ちる | 先行サーブのGTラベルを返球の役割と、その役割を使う集計セルに伝えました。`test_a_gt_attempt_that_releases_an_s3_hold_marks_the_contact_on_fixed_routes` |
| S4の出力がライン評価の分母を変える | V4の順序から着地後の参照を確定し、着地前と順序不明を別に数えました。`test_returned_in_reference_membership_depends_on_v4_order` |

69クリップの再監査は **338.54秒、終了値0** でした。Aの第1サーブ成功率19/19と深さ4 m以上の確定着地アウト率0/23は、どちらも分母0の算出不可になりました。同じ深さの幾何候補率は1/30です。レビュー対象のAの返球4件すべてを、打球数セルの `draft_unit_ids` とGTラベルで追跡できました。

着地後の返球は149件で、幾何判定が出たのは142件（95.3%）でした。着地前49件と順序不明37件を別に計上し、`clip_000/e003` のS4行を外しても参照集合と評価結果が一致しました。GT未指定との差が出たセルは、既定487→287、low込み495→295、下書き除外63→17でした。

最終HEADで **単体321件（12.34秒）、PostgreSQL結合33件（37.02秒）、境界検査48件（67.76秒）** が通過しました。`db check`、Ruff・mypy、`kg_validate`、`kg_repro_paths` も通過しました。両PRの更新HEADでCIの起動を確認しました。`clip_041` の映像照合、線際の精度、v6での再評価は残っています。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}