# #2702 primary 第7ターン: parityが通らなかったTRT16を診断点として全件計測する

## 結果の受け入れ

workspace 4 GiB の排他ジョブ（`...i2702-codino-trt16-qualify-4gib-b1`）の結果を受け入れる。
- 両モデルとも plan はできた。workspace 4 GiB で、Myelin の memory 不足は解消した。
- 共通の parity 基準（4画像、全人物行、PT16 対 TRT16）はどちらも通らなかった。

| | IoU P05 | score差 P95 | 欠測率 | 余剰率 |
|---|---:|---:|---:|---:|
| Swin-L | 0.779 | 0.0115 | 8.1% | 11.8% |
| ViT-L | 0.709 | 0.0107 | 11.0% | 10.1% |

- TRT16 を逆順に流したときは、出力が完全に一致した。

## 方針の変更（親の判断）

第5ターンでは「parity が通らなければ TRT16 は欠測で確定」と指示した。これを次のように改める。

既存比較には前例がある。parity に通らなかった TensorRT の plan も診断点として全件で実測し、表と図には残したうえで frontier からは外している（ECDet-L COCO の初回 plan と、README の「Measured TensorRT diagnostic points stay visible ... excluded from the frontier」）。

また、全人物行の不一致には、低 score 行の Soft-NMS 後の入れ替わりが含まれうる。CPU FP32 と PT16 の比較でも、全行では通らず、score ≥0.50 ではすべての行が対応した。今のままでは「変換の不具合」なのか「低 score 行の揺らぎ」なのかを区別できない。

## 1. 投入前のコード（明示的な診断経路）

- TRT16 の accuracy と speed は、今は通過した parity receipt を要求している。これを変えず、通らなかった parity receipt を明示して指定する診断用の経路を追加する。
- その receipt には `parity_failed_diagnostic` のような状態と、通らなかった parity receipt の hash を必ず残す。
- 通常の経路では、黙って通過扱いにしない。
- 同じ receipt の criteria には `reference: same model PT32` と記録されている。これは共通の比較器が固定で出している文言で、実際の参照は PT16 である。実際の参照を CODINO.md と evidence に明記する。共通の src を変える場合は最小限にとどめ、テストを付ける。
- テストと pre-commit を通して commit する。

## 2. 投入（毎回、直前に queue が空いていることを確かめる。他のジョブがあれば投入せず `needs_parent`）

既存の 4 GiB plan を使い、両モデルについて次の2つを、モデルごとに別プロセスで、専有枠で投入する。全 job ID を `wait.kind: "queue"` で宣言して終える。
- TRT16 の全件精度（B=1、6,844画像）
- TRT16 の速度 B=1（固定の96画像、30 warm-up、300反復）

runtime の NVML ピークも記録する。

## 3. 結果を受けたターン（CPU のみ）

1. 全件の予測から、PT16 対 TRT16 を共通の比較器で比べる。全行と、共通 score ≥0.50 の行の両方で比べる。ECDet の full-cohort 比較と同じ形にする。
2. Recall@0.50/0.75、小人物、共通 score の Recall を PT16 と比べる。
3. 比較表と Pareto 図に「TRT16（parity 不合格・診断点）」として載せ、frontier からは外す。
4. 変換の不具合なのか、低 score 行の揺らぎなのかの判断と、その根拠を CODINO.md と COMPARISON.md に書く。
5. その後は第5ターンの指示 3（最終版の push、pre-push の規約テスト、PR 本文の更新、完了条件5項目の充足状況の報告）に進み、`done` で返す。PR は `Refs #2702` のままにする。

B=2、層精度の変更、別 backend は扱わない。
