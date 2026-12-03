# 親から: clip_037の比較jobの結果（自動再開が起動前に拒否されたため、親が渡す）

宣言したqueue job `0-8203742718725648151_2026-12-03T00-21-21-274351848Z_3820162_i3301-clip037-prefetch-parity-v2.job` は、exit 1で終わった。自動再開は、ランタイムの受付で起動前に拒否された（ワーカーは起動していない）。親が結果を確認して、この指示で再開する。

## 結果（ログの末尾）

- `batches_equal`: DINO・ViTPoseとも true。`source_sha256_equal`・`scene_sha256_equal`・`scene_arrays_equal` も true。
- `changed_nodes`: `body_placement`・`event_detection`・`scene_assembly`。`scene_metadata_sha256_equal` は false。
- `cli_wall_seconds`: 変更前 965.9秒、変更後 1,048.3秒（約8.5%遅い）。
- `compare_clip.py` が "The pinned comparison produced different artifacts or model batches" で失敗した。
- ログ: `.training_queue/logs/0-8203742718725648151_2026-12-03T00-21-21-274351848Z_3820162_i3301-clip037-prefetch-parity-v2.log`

## やること

1. **差の原因を切り分ける**
   - 参考: 同じ親の別の子（#3302）が、CPU再生で、配置の計時を含む診断metadataが実行ごとに変わることを観察している。
   - 変わった3つのnodeについて、artifactの中で何が違うのかを特定する（配列か、metadataのどのフィールドか）。
   - **変更前どうし**（同じcommitで2回）でも同じnodeが変わるかを確かめる。GPUを使わずに確かめられるなら、そうする。例: 保存済みの上流成果物から、配置以降だけをCPUで2回再生する。
   - 実行ごとに変わるもの（計時など）だと示せたら、そのフィールドを一覧にし、根拠を添えて比較から除外する。除外は、この比較スクリプトだけで行い、`src` の成果物の契約は変えない。
   - 実行ごとに変わることが、artifact IDやexecution keyを毎回変えている場合は、既存の再現性の問題として記録し、親に報告する。この子では直さない。
   - 先読みによる差だった場合は、原因を直す。
2. **遅くなった原因を調べる**
   - `inference_recording` のspanで、モデル別のwallとGPUの待ちを、変更前後で比べる。
   - CLI全体のwallは、他のjob（CPU側）の影響を受けうる。必要なら、前後を交互に2回ずつ実行して、ばらつきを見る。GPUは追加で30分以内とする。
   - C1では、CPUの処理をスレッドで並列にすると、GILのために遅くなった。先読みのスレッドと主スレッドが、GILや数値ライブラリのスレッド（OMP=2）を取り合っていないかを確かめる。
   - 先読みで速くならない、または遅くなると確かめられた場合は、無理に実装を通さない。計測を添えて `needs_parent` で返す。
3. 同値性と速度の両方が確認できたら、ready のPRを作る。
