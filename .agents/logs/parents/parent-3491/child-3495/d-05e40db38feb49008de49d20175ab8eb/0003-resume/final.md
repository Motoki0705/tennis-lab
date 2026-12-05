E008 は、train の終了原因 M3 を両モードで **25/46 → 26/46** に増やしました。追加された `clip_050` は、得点台帳の勝者 A と参照 v2 の `net_error`、決め手 e014、終端 e015（752フレーム）に一致しました。無介入の誤確定は0件です。

| モード | M1 得点後スコア | M2 勝者 A/B | M3 終了原因 |
| --- | ---: | ---: | ---: |
| 現行 | 28/47（±0） | 34/47（±0） | 26/46（+1） |
| 新版 | 30/47（±0） | 34/47（±0） | 26/46（+1） |

M4 の勝者保持と項目別の誤確定件数は、両モードの全劣化条件で baseline と一致しました。B5 の6条件では、`clip_050` のサーブ結果 `in` が正しく確定し、ラリー終端は追跡欠けで保留されました。E4 では両モードとも、baseline からの誤確定と5条件の経路欠落が残り、`compare` は `adopt: false` を返しました。

規則は、3D で裏づけた着地の全候補がサービスボックスのイン側に 0.12 m 超あり、反対側の返球まで実測が連続する場合に適用します。0.12 m は E002 の局所軌道残差から得た較正値を E008 の独立した定数に転記しました。[22点の保留分析](https://github.com/Motoki0705/tennis-lab/blob/bfd1ade85204f56a0bbb5982e13bdb40d8fba6e7/outputs/e008/hold-analysis.md)

関連テスト88件と Ruff・mypy の pre-commit が通りました。初回の baseline は保存時検査が train の合算 `overall` を拒否したため、検査を修正して再測定しました。再測定は全28条件で既存記録と一致しました。[実行コマンド・全条件の表・SHA-256](https://github.com/Motoki0705/tennis-lab/blob/bfd1ade85204f56a0bbb5982e13bdb40d8fba6e7/outputs/e008/E008.md)

実験 branch `codex/parent-3491-issue-3495-e008` を push し、リモート HEAD が実行 commit `bfd1ade85204f56a0bbb5982e13bdb40d8fba6e7` と一致することを確認しました。[コミット](https://github.com/Motoki0705/tennis-lab/commit/bfd1ade85204f56a0bbb5982e13bdb40d8fba6e7)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}