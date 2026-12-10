CPU 上の vLLM とオフライン評価で、golden 10件 × 2条件の入力 token ID が全20入力で一致しました。[照合記録](https://github.com/Motoki0705/tennis-lab/issues/4067#issuecomment-7554273497)

規約テストの指摘を受け、内部ワーカーを共通 CLI から呼ぶ構成に修正しました。最新コミット `2d70cae3bddc` で回帰141件と pre-commit に合格しました。この版で CPU 照合と規約テストを再実行中です。規約テスト合格後に PR を作成します。

GPU 実配信の検証は、#4068 の重み配置と共有 queue の排他枠を待っています。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T142721Z_7416b2ff66c6_i4067-vllm-cpu-render-parity-entrypoint","20261209T142721Z_4a60bb4f8945_i4067-prepush-publish-v5"]},"pr":null,"head":"2d70cae3bddc4b45d249bfcccc1a60cb707f678b","verification":[{"status":"passed","summary":"c7e825e71017のCPU vLLM照合でgolden 10件×2条件の入力token IDが全件一致"},{"status":"passed","summary":"2d70cae3bddcで回帰141件とpre-commitに合格"},{"status":"not_run","summary":"M2実配信の時間切れとGPU解放、4モデルのL2、各64件のL3、3配信形式比較は重み配置と共有queueの排他枠待ち"}]}