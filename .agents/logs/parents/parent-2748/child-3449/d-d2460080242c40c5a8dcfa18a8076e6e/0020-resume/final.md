C23の正式レビュー4件を修正し、両PRにpushしました。

| PR | ブランチ | 完全なHEAD |
|---|---|---|
| [#3461](https://github.com/Motoki0705/tennis-lab/pull/3461) | `codex/parent-2748-issue-3449-primary` | `1b0cd1b5b70289f81f48eb835b0643696ef2cf23` |
| [#3462](https://github.com/Motoki0705/tennis-lab/pull/3462) | `codex/parent-2748-issue-3449-record` | `a3adaccb5f541c4df6a177a5d020e452dab82713` |

- `sequence_store.py` で候補窓の接触IDを照合しました。C15の開発78スコープ・5,718窓で差分0件でした。凍結後の確認に使った48スコープもこの照合に含まれます。
- `statistics_sequence.py` で、同じsplit内で完結するゲームの帰属保留を集計に残しました。全試合DPの開発12条件・120セルで候補数と保留数が増えました。120セルの確定分母は前後とも0で、**P・F・U・Nの判定と開発の選択水準の差は0件**でした。 [変更セル一覧](https://github.com/Motoki0705/tennis-lab/blob/a3adaccb5f541c4df6a177a5d020e452dab82713/knowledge/runs/run-i3449-sequence-error-propagation/review-audit/changed-cells.csv)
- `development_reference.py` で開発の接続をtrain・valに制限しました。測定時のSQLを再現し、58本の参照ハッシュが保存値と一致しました。測定後に追加した接続では、元のtest参照表へのSELECTが `42501` で拒否されました。
- `assessment_scope.py` と `confirm_sequence.py` で、採点に使うDB行から世代指紋を再計算しました。開発156スコープは全件一致し、そのうち確認に使った96スコープも一致しました。

読み取り監査 `20261203T222132Z_691a92607596_c23-review-archive-audit` は終了値0、2,819.578秒でした。推論の再生とtest参照の再読込みは各0回です。凍結と元のtest結果を保全し、訂正は別節・別ファイルに収録しました。 [監査記録](https://github.com/Motoki0705/tennis-lab/blob/a3adaccb5f541c4df6a177a5d020e452dab82713/knowledge/runs/run-i3449-sequence-error-propagation/README.md#監査結果)

関連テストは追加5件を含む71件が通過し、うち15件がPostgreSQL結合テストでした。push前の規約テストは #3461 が287件、#3462 が188件通過しました。GitHub CIは #3462 が成功し、#3461 は実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}