#3093 の実機投入で見つかった2件を修正しました。

- LSF `3447` は、8スロット要求が `gpu` キューのホスト当たり上限1を超えたため `PEND` になりました。開始前に取り消し、`EXIT` を確認しました。既定値と投入例を1に修正した PR の HEAD は `8494d017593d10cfad39298ab45be70d057bba29` です。E2E 2件、pre-commit、push 前規約テスト127件が通りました。 [PR #3230](https://github.com/Motoki0705/tennis-lab/pull/3230)
- 1スロットで起動した LSF `3449` は、Drive の入力3単位・39ファイルを照合した後、学習開始前の CUDA 確認で `failed / run_storage_error` になりました。Python 3.6.8 で原因を再現し、修正後に終了値と標準出力を取得できることを実機で確認しました。PR の HEAD は `84c6ce9d920a45e0290a4069392cd21e7bdebc1a` です。回帰テスト1件を含む4件、pre-commit、push 前規約テスト120件が通りました。 [PR #3232](https://github.com/Motoki0705/tennis-lab/pull/3232)

修正版を指定した再投入と監視を登録しました。Drive で学習の `running` と heartbeat を確認した時点で、VPN 切断を親へ依頼します。#3095 も同じキューを使うため、投入時は `--cpus 1` が必要です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T015226Z_491ab4bce03d_meiji-ia-3093-subprocess-running"]}}