規約テストで失敗した回帰テストの import を、具体的なモジュールを参照する形に修正しました。HEAD は `c55148ae86248fd37f2dfb741d5bc95f0c4c581c` です。pre-commit、対象テスト48件、失敗していた静的 import 検査が通過しました。 [PR #3139](https://github.com/Motoki0705/tennis-lab/pull/3139)

シーン照合を追加した `3c6bbca336480cf4ba9ef0429491c14519c5630f` では、全69クリップの実データを再実行し、GT・Auto・照合結果の7文書が前回とバイト一致しました。現 HEAD への差分はテストの import 1行です。push 前の規約テストを再実行しています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T164515Z_d49b4436b7a7_meiji-v6-identity-round2-prepush-retry"]}}