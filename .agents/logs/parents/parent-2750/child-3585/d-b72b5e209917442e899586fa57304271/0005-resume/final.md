CPU LSF 3576 は、重み 2 ファイルの SHA-256 を確認した後、`tokenizer.json` の参照切れで停止しました。リンクを修復し、M2 の全 11 ファイルが新 root 内で参照できることと、評価資産の SHA-256 が固定値と一致することを確認しました。

`eval-3585` の接続・環境診断は正常です。val 848 件のファイル集合 1,434 個も一致しました。CPU LSF **3577** で全ファイルの SHA-256 を照合中です。完了後に GPU スモークへ進みます。[実行記録](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7438121271)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T124452Z_a4cf20f63bbb_i3585-final-asset-verification"]}}