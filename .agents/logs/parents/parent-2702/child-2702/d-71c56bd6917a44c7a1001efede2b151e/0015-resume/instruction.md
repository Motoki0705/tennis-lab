# #2702 primary 第5ターン: workspace 4 GiBでのTRT16 build、そこからの第2段

自動再開の上限に達したので、親が手動で再開する。第4ターンの診断4件は受け入れる。最後の query head 単体 build（exit 1）も含む。

診断で分かったのは次のことで、どれも具体的な原因として十分である。
- 失敗の直接の原因は、Myelin planner の内部予算がメモリ必要量に届かないこと。
- 必要量（verbose ログの "Need"）は次のとおり。
  - Swin-L 全体: 2,950,310,912 B（level 3）/ 2,871,855,104 B（level 0）
  - Swin-L query head 単体: 2,872,595,584 B
  - ViT-L 全体: 2,896,959,488 B（2 GiB 時の予算は 2,844,145,008 B で、不足は約 53 MB）
- 必要量のほとんどは deformable attention を含む query head が占めている。
- 予算は workspace とともに増える。どちらのモデルも必要量は 3 GB 弱で、workspace 2 GiB では足りなかった。

workspace は build 時の資源で、計算精度やグラフを変えない。主条件の TRT16 のまま、workspace の値を明記して既存比較との違いとして記録する。親の判断として、次の第5段を追加で認める（第4ターンの上限4件とは別枠）。

## 1. workspace 4 GiB での全体 build と parity

1. 投入の直前に `status` と `list` を確認し、実行中・待機中のジョブが0件のときだけ投入する。他のジョブがあれば投入せず、`needs_parent` で返す。
2. 両モデルとも、照合済みの B=1 ONNX から、新しい engine dir に workspace 4 GiB・最適化レベル 3（既定）で全体 build する。
   - 層精度は変えない。
   - 14 GiB device guard、host RAM guard、時間上限はこれまでどおり付ける。
   - verbose は不要だが、失敗したら Myelin の budget / need が残るようにする。
3. build に成功した plan ごとに、PT16 との parity を逆順込みで取る。
4. このターンの未 push の commit（effe8d1、00b5d66、9447f09 と第4ターンの最終診断の記録）は、投入前に記録・検証して push しておく。ジョブが queue にある間は、ジョブが使うファイルを変更しない。
5. 全 job ID を `wait.kind: "queue"` で宣言して終える。

## 2. 結果を受けたターン

- **parity が通った plan**: 第2段として TRT16 の全件精度と速度 B=1 を投入してよい。投入前の queue 確認は同じ。
  - 結果は比較表、Pareto 図、CODINO.md、run README に反映する。
  - runtime の NVML ピークも記録する。
- **4 GiB でも build できない、または parity が通らない場合**: 原因（budget / need、parity の指標）を記録し、その条件の TRT16 は欠測として確定する。それ以上の workspace、層精度の変更、別 backend は試さない。
- **B=2**: 今回は扱わない。理由（主条件を優先し、ViT-L は B=2 で attention 行列が倍になる）を記録して未計測にする。

## 3. まとめ

TRT16 の扱いが決まったら、次を済ませてから `done` で返す。
- 比較表・Pareto 図・診断・overlay の最終版を commit・push する。
- pre-push の規約テストを通す。
- PR 本文を更新する。closing は親が判断するので、`Refs #2702` のままにする。

最終報告には、完了条件5項目それぞれの充足状況と根拠のリンクを書く。DINOv3 7B は人間の回答待ちとして、別に書く。
