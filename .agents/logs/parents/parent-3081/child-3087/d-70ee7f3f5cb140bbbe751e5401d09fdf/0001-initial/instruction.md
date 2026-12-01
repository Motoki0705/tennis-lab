# #3087 LSF排他の挙動・I/O速度を確かめる

担当: #3087。issue本文の範囲と Acceptance に従う。大学の規則の項目は親が完了済み（issueのコメントを参照）。残りは次の2つ。

1. **LSFの試験ジョブ**: `-gpu "num=1:mode=exclusive_process:j_exclusive=yes"` で短いジョブを投げ、次を確かめる。
   - ジョブ中のGPUの compute mode が排他に切り替わるか、終了後に戻るか。
   - ジョブ内の `CUDA_VISIBLE_DEVICES` などGPU関係の環境変数と、`bjobs -l` に出るGPUの割り当て。
   - `bkill` のときに届くシグナルの順序と猶予（SIGINT・SIGTERM・SIGKILL など）。traps で受信時刻を記録するジョブで測る。LSFの設定（`bparams -a`・`bqueues -l gpu` の JOB_TERMINATE・TERMINATE_WHEN など）とも照合する。
   - 同じキューに2本目を投げたときの待ち方（PEND の理由）。
   - GPUの演算は不要。システムのCUDAや Python 3.6 で済む範囲でよい。torch の環境は #3085 が別に作っている。
2. **I/O計測**:
   - `[local path]`（NFS）とローカル `[local path]` の読み出し速度を測る。小さいファイル多数（例: 約100KBを数千〜1万個）と大きいファイル少数（例: 数GB）の両方で測る。キャッシュの影響を避けるため、書き込み後に別のファイルを読むなど方法を工夫し、その方法も記録する。
   - サーバーとDriveの間の転送速度を、rclone で上り・下りとも測る。置き場所は `gdrive:tennis_lab/operations/meiji-ia/_probe-3087/`。計測後に削除する（`--drive-use-trash=false`）。
   - 計測はLSFの `cpu` キューのジョブで行うか、ログインしたサーバー上で行うかを選び、理由を書く。
   - 終わったら `probe-3087` などの試験用ファイルを消す。
3. **入力の置き場所の既定**: 計測結果から、学習・推論の入力を `[local path]` と `[local path]` のどちらに置くのを既定にするかを提案する。`[local path]` が消える性質と速度の両方を考える。

成果物: 結果は #3087 にコメントする。試験ジョブのスクリプトと出力の要点、計測コマンドと結果（MB/s、ファイル数・サイズ）を含める。PRは不要。repoのファイルは変更しない。

最終メッセージに、各 Acceptance の結果とコメントのURL、入力の置き場所の提案、skill（#3092）の lsf_job.sh が前提にすべき事実（シグナルと猶予など）を書いて `done` で返す。

## meiji-ia 共通の前提（親 #3081）

詳細設計は所有者だけが読める文書にあるため、要点をここに書く。親 #3081 の本文（全体方針・合意事項・未決事項）も読むこと。

- **接続**: WSLから `ssh -o BatchMode=yes meiji-ia`（`[local path]` の別名、鍵認証）。ログインシェルは csh なので、複数行の処理は `ssh meiji-ia 'bash -s' <<'EOF' … EOF` で流す。学外からはWindowsのVPN（人間が多要素認証）が必要。接続がタイムアウトする・名前解決できない場合は再試行を繰り返さず、VPNの再接続が必要として `needs_parent` で返す。
- **サーバー**: RHEL 8.10、A100 80GB ×1、ドライバー 570.195.03（CUDA 12.8 まで）、`[local path]`、システムの Python は 3.6 のみ、sudo なし、environment modules・Apptainer なし。`docker` は podman の互換コマンドで、rootless は subuid 未登録のため動かない。LSF 10.1 の `gpu` キュー（ホストあたり1ジョブ）。40コア、メモリ376GB。
- **容量**: ホームは上限1GB（空き約440MB）。環境・キャッシュ・データをホームに置かない。`[local path]`（NFS、27TB）は予告なく消えることがある一時領域。作業ルートは `[local path]`。その下を `checkout/`・`venv/`・`data/`・`runs/`・`opt/`（ツール類）・`cache/` に分ける（詳細設計）。ローカルの `[local path]` は約550GB空き。
- **大学の規則**（2026-12-01、人間が大学に確認）: LSF経由は必須ではない。GPUの占有期間に指定はない（当面は無制限と仮定）。bsub でGPUを排他確保してよい。ストレージ容量に制限はない。外部への転送・SSHでの自動接続などは、ある程度自由に使ってよい。
- **GPUの使い方**: GPUを使う処理は必ず `bsub -q gpu -gpu "num=1:mode=exclusive_process:j_exclusive=yes"` のジョブで行う。ログインしたサーバー上で直接GPUを使わない（`nvidia-smi` の照会は可）。投入前に `nvidia-smi` で他人の使用を確認し、使われていれば割り込まない。GPUジョブは短く区切る（別の子も同じキューを使う）。
- **Drive**: サーバー専用の rclone 設定がサーバーの `[local path]` にある（remote `gdrive:`、プロジェクトの root は `gdrive:tennis_lab`）。この設定の中身を表示・複製・ログ出力しない。issue・PR・ログに token を残さない。サーバーには rclone が入っていない。使うときは公式バイナリを `https://downloads.rclone.org/<版>[local path]` から取得し、同じ場所の `SHA256SUMS` で照合する。WSL側は既存の tennis-drive skill（`.agents/skills/tennis-drive/`）を使う。
- **公開repo**: issue・PR・コード・コメントに、大学のアカウントID・ユーザー名・サーバーのホスト名とIP・セキュリティ上の弱点（権限設定の不備など）を書かない。`meiji-ia`、`$USER`、`<user>` で表す。
- **人間との連絡**: 人間への質問・依頼は親が行う。必要なら理由と選択肢を最終メッセージに書き、`needs_parent` で返す。
