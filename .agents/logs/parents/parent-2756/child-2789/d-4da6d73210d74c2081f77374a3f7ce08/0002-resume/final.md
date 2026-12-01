#2851 を取り込んだ `main` の `5e7562933d4d158386d2f2688cc5737f05ddfce5` へ載せ替えました。`codex/parent-2756-issue-2789-primary` の新HEADは `2781f9734e2e318877836bb274bd4537758f3094` です。`git range-diff` で実装差分の一致を確認しました。

載せ替え前は横断 pytest 2,634件と video batch CLI 2件が通過しました。新HEADでも328モジュールの境界違反は0件で、故障注入27件、analytics 単体155件、Ruff・mypy が通過しました。#2827 との仮マージでも境界違反は0件です。

追加されたセットアップCLIと設定台帳を含め、新HEADで横断 pytest・PostgreSQL・CLI/UI・保存済み成果物の検証を再実行しています。結果を照合してから ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T071506Z_3f86703704ab_tennis-scene-pytest-rebase-2789","20261129T071506Z_a3189534f0fe_tennis-scene-postgres-rebase-2789","20261129T071506Z_10809f9406a8_tennis-scene-smoke-rebase-2789","20261129T071506Z_5b3ef5d1c208_tennis-scene-archives-rebase-2789"]}}