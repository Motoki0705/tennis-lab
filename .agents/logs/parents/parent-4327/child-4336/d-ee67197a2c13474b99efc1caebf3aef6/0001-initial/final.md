`b273f79e417c0d400b321f48c2d9082b674abad2` に全語彙 token entropy を実装しました。既存の評価 CLI に `token-entropy` を追加し、prompt の SHA-256 照合、思考・回答別の集計、途中再開を組み込みました。生成記録に含まれる stop token は集計に含めます。

追加11件を含む pytest 64件と pre-commit が通過しました。push 前の規約テストは修正版で再実行中です。meiji-ia では環境を揃える CPU bootstrap を LSF 4288 で開始しました。両ジョブの成功確認後、A1 と DB QA の val 各8 completion で直接計算との差・時間・VRAM を測り、PR に記載します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T090122Z_d7bbeaf86603_entropy-4336-prepush","20261211T090034Z_39fd972ec7a5_entropy-4336-bootstrap"]},"pr":null,"head":"b273f79e417c0d400b321f48c2d9082b674abad2","verification":[{"status":"passed","summary":"追加11件を含むpytest 64件とpre-commitに合格"},{"status":"not_run","summary":"prepushの再実行結果待ち。実モデルGPU smokeはCPU bootstrap（LSF 4288）の結果待ち"}]}