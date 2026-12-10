初回の実機検証は、Open WebUI の初期DBセットアップが起動確認の180秒上限に達して終了しました。推論要求は送られていません。

`cc643885b4db54402e78f95557a642d51d91993a` の push 前の規約テストは278件すべて合格しました。現在はCPUで新しいUIデータベースの初期化とリプレイのブラウザ確認を行っています。その結果を受けて、準備済みの環境で6モデルの実機比較を再試行します。[#4069 の進捗](https://github.com/Motoki0705/tennis-lab/issues/4069#issuecomment-7571234448)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T010207Z_ebe2a9f83814_i4069-uipreflight"]},"pr":null,"head":"cc643885b4db54402e78f95557a642d51d91993a","verification":[{"status":"passed","summary":"push前の規約テスト278件が合格。規約テスト入口の所要237.92秒"},{"status":"failed","summary":"初回GPUジョブはOpen WebUIの起動確認で180秒上限に達した。推論要求0件"},{"status":"not_run","summary":"新規UIデータベースのCPU準備とリプレイ確認が終わり次第、6モデルの実機比較を再試行"}]}