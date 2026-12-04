val 専用の評価ランナー、JSONL 保存・再採点、バッチ推論を実装しました。HEAD は `5114fc8d6ab51ee4dbba00abe5c5f3ebf147e278` です。関連 pytest は37件通過し、pre-commit の Ruff と mypy も通過しました。

meiji-ia の `[local path]` では、環境構築、4モデルの固定重み取得、別 vLLM 環境の構築が完了しました。Drive から取得した val 848件と参照映像1,432ファイルの SHA-256 を照合し、mode 700 の領域に配置しました。4モデルの固定 processor で、3由来の実映像をそれぞれ入力テンソルへ変換できました。

| 項目 | 固定値 |
| --- | --- |
| 環境構築コミット | `9745f3f54de2fe61d79b4ef63d7efa7ac30e7398` |
| val 専用 manifest | `e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db` |
| `val.tar` | `ecebcd6c316813cb5193a56f6c85789ed07c14c47e70ab6caf2913826e08522b` |

push 前規約テストを独立ジョブへ投入しました。成功確認後に同じ HEAD を meiji-ia に同期し、排他GPUジョブで短時間検証を始めます。PR、vLLM 照合、速度・VRAM の実測、A0 全件評価と knowledge 記録は未完了です。ここまでの GPU 使用は0時間です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T073624Z_ae554c065d94_prepush"]}}