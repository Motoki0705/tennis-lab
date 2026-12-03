# #3088 調査報告への回答（承認）

人間の判断（2026-12-01、会話でのAskUserQuestionへの回答。原文の選択肢）:

1. 標準資産の配置: 「1か所にまとめる (推奨)」 — 16点を `ckpt/tennis_scene/standard-v1/` に、導入カタログの相対pathで置く。court・ball は Hugging Face の固定revision `609f936d2dc9e09a5f7ad14accda0efb74518f7d` の公開推論版を使う。既存 `ckpt/dinov3/` との重複は許容する。
2. SMPL-X・SMPL-H: 「非公開Driveに置く (推奨)」 — 展開済みの固定7点を標準一式に含め、WSL・meiji-ia とも同じ手順でDriveから取得する。本人の非公開Driveにだけ置き、共有・再配布はしない（Driveの共有設定を変えない、公開repo・公開データセットに含めない）。
3. 重複3件の整理: 「参照確認後にゴミ箱へ (推奨)」 — `data/` 直下のDINOv3重み4点、`staging/court-scene-assets-a9281d9a41e39fc9/`、空の最上位 `synthetic_data_generation/` が対象。repo のコード・設定・README・knowledge・Colab記録からの参照がないことを確かめ、残す側（`ckpt/dinov3/`、`-verified` 版）とSHA-256で照合してから `drive.py` でゴミ箱へ移す（完全削除はしない）。参照が見つかったものは移さず、理由を報告する。この3件以外は削除しない。

親の判断（報告どおりに承認するもの）:

- E2Eの入力は `clip_037`。`data/tennis_multiview/processed/meiji_4cam/synchronized-clips-v1/videos/video_000/clips/clip_037/` に新規配置する（stagingの元は残す）。
- 小規模学習のデータ（B00 の court store、TennisCourtDetector-v1）は現位置のまま、期待manifestを付ける。
- 既存の旧archive・outputs・colab-* などは現位置で維持し、規約に「旧配置」として記録する。

このターンでやること:

1. tennis-drive の storage-policy（正本）に配置規約を反映するPRを作る（EXTERNAL_ASSET の対応、各rootとDriveの対応、manifest のsidecar形式、運用記録の置き場所、旧配置の扱い）。二重管理にならないよう、ほかの文書からは参照する。
2. 上の配置（標準一式16点、clip_037、小規模学習データの manifest）を `drive.py copy` などで行い、移動前後の対応と照合結果を #3088 に記録する。
3. 重複3件を上の条件でゴミ箱へ移し、結果を記録する。
4. WSLで `drive.py download-tree --expected-manifest` による取得・照合を、標準一式・clip_037・小規模学習データのそれぞれで行い、結果JSONを記録する。
5. meiji-ia 側の取得・照合は、サーバーで Python と rclone が使えることが前提になる。#3085（実行環境）が同時に進行中なので、その成果物がまだなければ、`[local path]` に置いた uv の Python と、SHA-256 照合した rclone で行ってよい。サーバーの Drive 設定ファイルの中身は表示しない。できない場合は、何が足りないかを報告する。

ready PR を作り、PR番号・完全なHEAD・各 Acceptance の証拠を報告して返す。
