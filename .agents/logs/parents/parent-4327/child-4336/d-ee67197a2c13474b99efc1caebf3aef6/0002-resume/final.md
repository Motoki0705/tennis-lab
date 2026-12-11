対象 HEAD `b273f79e417c0d400b321f48c2d9082b674abad2` は push 前の規約テスト163件に合格し、GitHub に push 済みです。meiji-ia の環境構築も LSF 4288 の正常終了と入力ハッシュで確認しました。

排他 GPU smoke は LSF 4289 で実行中です。上限は9分で、A1・DB QA の val 各8 completion を使います。完了後に chunk なしの直接計算との差、所要時間、VRAM を照合し、PR を作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T091339Z_1e3af80b09b7_entropy-4336-smoke-4289"]},"pr":null,"head":"b273f79e417c0d400b321f48c2d9082b674abad2","verification":[{"status":"passed","summary":"pytest 64件、pre-commit、対象HEADのprepush 163件（244.37秒）に合格"},{"status":"passed","summary":"meiji-ia CPU bootstrap LSF 4288はDONE。対象HEADと環境入力ハッシュが一致"},{"status":"not_run","summary":"排他GPU smoke LSF 4289の結果待ち。run 20261211T091026Z-7f14、LSF上限9分"}]}