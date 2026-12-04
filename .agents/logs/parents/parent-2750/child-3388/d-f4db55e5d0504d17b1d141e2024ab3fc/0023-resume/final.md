HEAD `5de83057d2e15dc0a0e12f8ef386fbd2df615df5` に、vLLM の連続バッチ処理、入力先読み、完了順の逐次保存・再開、候補ごとの seed を実装しました。関連 pytest 40件と pre-commit は通過しました。

比較元の LSF 3485 は、`nvidia-smi` のタイムアウトで4/64件を保存して終了しました。4件すべて停止トークンで終了し、思考長は中央値7,233、p95・最大8,153トークンでした。採点は `no_event` 1件、`parse_error` 3件です。64件分の上限判定は保留し、採取タイムアウトの再試行を実装しました。[#3388 の実行記録](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7397780522)

規約テスト通過後、3484 から照合済みの同じ64件を使い、非思考モードの出力一致と処理速度を検証します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T012239Z_9e350face4eb_prepush"]}}