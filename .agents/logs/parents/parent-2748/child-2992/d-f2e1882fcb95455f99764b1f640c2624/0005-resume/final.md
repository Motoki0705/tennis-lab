全長33チャンク・116,711フレームのボール検出が完了し、入力ハッシュと完了記録が一致しました。GPU half 枠の占有は約 **1時間38分29秒**、検出・2D点選択の実行は **1時間35分03秒**でした。 [検出の記録](https://github.com/Motoki0705/tennis-lab/blob/bf83bdb578d59f197a45591fde2bf5d58df9bbc8/knowledge/runs/run-i2992-auto-ball-coverage/full-chunk-evidence.json)

現行条件と事前登録した10候補を、train 47本・val 11本で比較する CPU ジョブを起動しました。保存済み1チャンクで現行条件の再現を照合してから、全量を採点します。候補の採否は比較完了後に確定し、test はその後の1回評価に残しています。

単体20件、Ruff、mypy、knowledge 検証が通過しました。main の採番更新に合わせて記録ノードを160へ移し、比較コードと検出記録を push しました。 [実装 HEAD `d77c27dda1d9fc59a244a57e3792d6924fe8b59a`](https://github.com/Motoki0705/tennis-lab/commit/d77c27dda1d9fc59a244a57e3792d6924fe8b59a) · [記録 HEAD `bf83bdb578d59f197a45591fde2bf5d58df9bbc8`](https://github.com/Motoki0705/tennis-lab/commit/bf83bdb578d59f197a45591fde2bf5d58df9bbc8) · [記録 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46475339926)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T173703Z_05d29dde9da3_i2992-train-val-v1"]}}