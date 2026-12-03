[#3187](https://github.com/Motoki0705/tennis-lab/pull/3187) の4指摘を同じbranchで修正しました。修正HEADは `916e8deb5a263a98b8fd90af80fa912b0e583993` です。

- train 47クリップ・414イベントで窓長の根拠を作り直し、前2秒・後3秒を維持しました。候補取得と教師シート描画はval/testを描画前に拒否します。
- 共通採点 `score_clip` とV4固有の除外を別々に記録しました。指摘された別クラスの2件はFPに戻り、V4の非TP割合はtrain 7.11%、val 4.90%、test 6.82%です。
- SFT教師の観測・時系列・根拠を共有入力に限定しました。確定サーブの `no_event`、未確定ボレーの確定化、ポイント外バウンドの `no_event` が拒否されることを回帰テストで確認しました。

関連pytest 43件とpre-commitは通過しました。改訂版v2の完全生成、旧版との窓・映像の照合、push前規約テストを登録済みです。結果確認後に同じPRへpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T001908Z_ef79ecf079b0_i3135-review-v2-release","20261202T001912Z_22babb225570_i3135-review-prepush"]}}