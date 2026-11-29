身体配置ソルバーを取り込んだ最新 `main` の `580c84a8c0dd11bf496d4141280ed6309cf1d675` へ載せ替えました。新HEADは `20177418196cac749a7c047c93a0884c265a57d0` です。#2789 の実装差分は `git range-diff` で一致しました。

載せ替え前は横断 pytest 2,645件、video batch CLI 2件、PostgreSQL結合20件が通過しました。新HEADでは330モジュールの境界違反0件、故障注入27件、analytics 単体155件、Ruff・mypy を確認しました。#2827 との仮マージも境界違反0件です。

新HEADで横断 pytest・PostgreSQL・CLI/UI・保存済み成果物の検証を起動しました。結果の照合後に ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T072714Z_4edfcdaa0c36_tennis-scene-pytest-solver-2789","20261129T072714Z_770d28cfc8dd_tennis-scene-postgres-solver-2789","20261129T072714Z_23e9cd698aa8_tennis-scene-smoke-solver-2789","20261129T072714Z_3e78682d8922_tennis-scene-archives-solver-2789"]}}