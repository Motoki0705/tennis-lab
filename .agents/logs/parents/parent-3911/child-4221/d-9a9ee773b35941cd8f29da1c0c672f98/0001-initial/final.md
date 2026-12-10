[#4228](https://github.com/Motoki0705/tennis-lab/pull/4228) を ready で作成しました。`[local path]` のイベント選択、教師ラベルの表示切替、カメラ番号付きプレビュー、導入済み環境の更新手順を追加しました。

登録簿との4,197件の照合、関連テスト85件、pre-commit、push 前の規約テスト272件が通過しました。Open WebUI のリプレイで明治の `cam0`・`cam3` と Web テニスの `cam0` を確認しました。[選択画面](https://github.com/Motoki0705/tennis-lab/blob/b7405badf42c79dc75130efb24b4edf02beed58d/outputs/event_vlm/serving/issue-4221/cpu-check-3/meiji-picker-in-chat.png) · [明治の比較画面](https://github.com/Motoki0705/tennis-lab/blob/b7405badf42c79dc75130efb24b4edf02beed58d/outputs/event_vlm/serving/issue-4221/cpu-check-3/meiji-comparison.png)

ブラウザの直接入力試行は送信段階で止まったため、旧フォームにIDを手入力して入力ハッシュを照合する独立ジョブを実行中です。vLLM での比較と固定A1 8件の token 照合は共有GPUキューに登録済みで、開始時刻は未確定です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T052307Z_e648c8564374_i4221-webui-replay-hash"]},"pr":4228,"head":"b7405badf42c79dc75130efb24b4edf02beed58d","verification":[{"status":"passed","summary":"関連85件、pre-commit、push前の規約272件が通過。登録簿4,197件と選択一覧が一致"},{"status":"passed","summary":"明治2カメラとWebテニス1カメラの実機リプレイを撮影。合成3・4カメラの配置と番号位置を検証"},{"status":"not_run","summary":"旧フォームとの入力ハッシュ照合は独立ジョブで実行中。vLLM実機比較とA1 golden 8件は共有GPUキュー待ち"}]}