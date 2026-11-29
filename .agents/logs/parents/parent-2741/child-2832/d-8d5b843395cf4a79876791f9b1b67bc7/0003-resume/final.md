#2832の検出証拠・来歴監査・AI目視ラベルを記録し、[PR #2876](https://github.com/Motoki0705/tennis-lab/pull/2876) をレビュー可能な状態で作成しました。ブランチは `codex/parent-2741-issue-2832-primary`、HEADは `0880f6d0ee689903e4e466e329ad145b95345b24` です。

- **検出証拠**　69クリップ×4視点、184,912 camera-frameを検証しました。初回は全件出力後に計測JSONの保存で失敗しました。修正後の再計測は2,840.66秒で完了し、552件のartifact参照が初回と一致しました。ピークRSSは3.08 GiB、CUDA予約は1.98 GiB、NVML使用量は2.40 GiBでした。NMS先頭とargmaxの不一致はtrainの同点1件です。[全artifactの照合結果]([local path])
- **val候補診断**　外部参照 `observed` 22,747件で、recall@1/@8はscore閾値前 **18.52% / 23.20%**、閾値後 **15.48% / 15.55%** でした。top-8に一致候補がない割合は **76.80% → 84.45%**。raw誤検出10,132件のうち一致候補が残ったのは273件 → 17件でした。現行処理の誤棄却は43/3,521件、LOESS変位は中央値3.17 px、p95 9.85 pxです。

| 目視監査 | 印で位置を確定 | 別座標 | 遮蔽 | 画面外 | 判断不能 |
| --- | ---: | ---: | ---: | ---: | ---: |
| val 300件 | 156 | 21 | 4 | 0 | 119 |
| test 300件 | 146 | 20 | 3 | 0 | 131 |

固定規則で選んだ600件を判定し、22クリップ分のラベルを評価側で読み戻しました。目視はCodexによる1巡で、人間による照合は未実施です。47/11/11の分割に時間重複はなく、testには既存の採点履歴があります。初版の外部参照のモデル名と実行IDは未確認です。

最終HEADでラベルの再生成がバイト一致し、pytest 11件、Ruff、mypy、knowledge検査が通過しました。pre-commitのPythonフックは同梱スクリプトを対象外とするため、Ruffとmypyを直接実行しました。[Knowledge library CIは起動済み](https://github.com/Motoki0705/tennis-lab/actions/runs/46234763690)です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}