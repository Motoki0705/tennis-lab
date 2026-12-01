人物の向き補正と短いメッシュ欠落の補完を実装し、[PR #2847](https://github.com/Motoki0705/tennis-lab/pull/2847) を ready で作成しました。ブランチは `codex/parent-2743-issue-2743-impl`、HEAD は `97733a9169c0093ba85710765c1249597c167137` です。

- validation の `clip_033` で E0・E1・E2・E4・E5 の保存と読み戻しに成功しました。CPU 2スレッドで116.47秒でした。
- E4・E5 は8フレームの pose を補完し、メッシュ可用数が1,652/1,660から1,660/1,660になりました。root・回転は E0 と一致し、raw のハッシュ・観測配列・マスクも照合済みです。
- 12フレームの人工欠落では、元推定に対する root 誤差 P95 が E4 で41.6 mm、E5 で18.1 mmでした。30フレームの欠落は両構成とも上限で棄却されました。
- pytest は新規21件を含む29件が通過しました。pre-commit の Ruff・mypy も通過し、[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46225861385) はキュー登録済みです。

幾何参照との照合、全split評価、比較動画を使った採否判断、標準パイプラインと表示・エクスポートへの接続は後続工程です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}