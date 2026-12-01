結果に依存する確定経路を率の分子・分母から外し、31指標の採用規則を `statistics_confirmation.py` の `CONFIRMATION_POLICIES` に集約しました。保存セルと JSON・CSV に経路別の計数を出し、`metrics evidence` で除外理由と元映像フレームを照会できます。母集団が変わった11指標の定義版を更新し、境界検査には元フレーム換算に必要な `clip_studio.timeline` を追加しました。

- 実装 [PR #2919](https://github.com/Motoki0705/tennis-lab/pull/2919) — `4eb475fb28f874668ec46cdf03038ea28bcd9ed8`
- 監査記録 [PR #2921](https://github.com/Motoki0705/tennis-lab/pull/2921) — `f30ce6e12b794d45a043fec210445a68ddf54baf`

両PRは `main` 向けの ready です。着地アウト率・打球ミス率・終了原因・サーブ系の回帰4件は修正前に失敗し、修正後に通過しました。最終HEADで analytics 単体264件（10.16秒）、PostgreSQL結合29件（50.26秒）、境界検査48件（86.86秒）、`db check`、Ruff・mypy の pre-commit が通過しました。互換 manifest は該当13件すべてがバイト一致し、適用後の source digest は `fd5d9241…` から `e059c9fe…` に変わりました。

69クリップの再監査では、1,358セルの内訳が complete **52→43**、partial **775→313**、unavailable **531→1,002** になりました。観測着地226打球のうち独立したライン判定を採用できた打球は0件で、汎用の着地アウト率72セルはすべて分母0でした。ネット終了原因の比率もA・Bともに分母0となり、Bの第2サーブ時得点率は2/3でした。全工程の実測合計は403.042秒で、2回の再生成はバイト一致しました。チーム・ペア・個人で元フレームを延べ340件照合し、Bの右レーンで除外した21打球の理由と元フレームも取得しました。

CIは親のレビュー進行CLIに引き継ぎます。GTと幾何判定の接続は #2748 の後続子Issue、multiview-v6実データでの確定集計は #2882 のリリース後です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}