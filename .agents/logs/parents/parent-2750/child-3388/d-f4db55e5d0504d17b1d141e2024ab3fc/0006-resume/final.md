短時間検証を `-n 1` で再投入しました。LSF ジョブ **3468** は A100 で `RUN` に移行し、1スロットで開始できることを確認しました。M1〜M3 は各由来1件、batch size 2、上限30分です。

[meiji-ia のジョブ手順](https://github.com/Motoki0705/tennis-lab/blob/64bc9bd9e25417b06bd8f2a3abc107d9fe7a4ac4/.agents/skills/tennis-meiji-ia/references/jobs.md#L5)に `JL/H=1` を追記し、`submit.sh` の例を `--cpus 1` に更新しました。文書コミットは `64bc9bd9e25417b06bd8f2a3abc107d9fe7a4ac4` です。推論は検証済みの `c3d8de0fc7c1d979977d32cba635190e61ea8c67` で実行しています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T081614Z_8a4fe57ee93e_eval-3388-smoke-slot1"]}}