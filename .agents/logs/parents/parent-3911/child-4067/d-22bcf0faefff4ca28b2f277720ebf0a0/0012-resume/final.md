共通ベース LoRA を既定にし、1つの vLLM プロセスで4モデルを配信する設定に変更しました。応答本文・JSON・ログに実際の配信形式が入ります。ローカル版 `b769713d65911d96d8ff3a9324df82387a9e28b3` で関連テスト167件と pre-commit が通過しました。

追加検証は、保存済み run と同じ評価 CLI、val 64件の順序、生成条件を確認済みです。規約テスト通過後に [PR #4081](https://github.com/Motoki0705/tennis-lab/pull/4081) を更新し、オフライン評価2件と A1 の LoRA 配信1件を排他 queue に登録します。95%の基準は維持します。

#4081 は #4021 に先行してマージできます。DB QA で保存済み評価と同じ固定 JPEG を使う設定には #4021 のローダーが必要です。この依存関係は PR 本文にも追記します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T180203Z_51aa5bec0c1e_i4067-lora-default-prepush-and-queue"]},"pr":4081,"head":"cc0a1a88664227cdf8105a31ec5936b96335f581","verification":[{"status":"passed","summary":"ローカル版b769713d65911d96d8ff3a9324df82387a9e28b3で共通ベースLoRAの既定化、応答・ログへの形式表示、関連167件とpre-commitを確認"},{"status":"passed","summary":"保存済み評価と同一のCLIコミット、val manifest、64件の順序、初回の同時24件・バッチ上限32768をCPU上で確認"},{"status":"not_run","summary":"独立ジョブの規約テスト通過後にpushし、オフライン2件と共通ベースLoRA配信1件のGPU照合を登録"}]}