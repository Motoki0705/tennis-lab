# #3095 Meiji-4cam の1クリップを元動画から Tennis Scene 標準パイプラインで推論する

担当: #3095。issue 本文の範囲と Acceptance に従う。依存先 #3085・#3088・#3092 は merge 済み。

## 親の決定

- **作業ルート**: `TENNIS_MEIJI_IA_ROOT=[local path]` を使い、main の commit で bootstrap する（#3093 は別ルートで復旧訓練として runs と data を消すため、ルートを分ける）。
- **対象クリップ**: #3088 で配置して manifest を固定した `clip_037`（`data/tennis_multiview/processed/meiji_4cam/synchronized-clips-v1/videos/video_000/clips/clip_037/`、同期済みの4カメラ映像と `clip.json`）を第一候補とする。標準資産は `ckpt/tennis_scene/standard-v1/`（16点、manifest 固定済み）。別のクリップにする理由があれば、着手時に #3095 へ理由を書く。SMPL-X/H は非公開 Drive にだけ置く方針で、サーバーへの取得は実行に必要な範囲に限り、終わったら消す。repo・issue・PR に中身を出さない。
- **取得と preflight**: 入力・重み・外部アセットを `download-tree --manifest-pins` で取得・照合し、`src/tennis_scene/scripts/preflight.py` を通す。
- **推論**: skill の submit.sh で LSF に投入し、`src.tennis_scene.scripts.run_pipeline` の標準経路で実行する。SceneResult と診断を `--outputs` で Drive へ保存する（置き場所は storage-policy の OUTPUT に従う）。
- **WSL との比較**: 同じ commit・設定・入力で、WSL のローカル GPU で実行する。ローカル GPU は training queue 経由（`.agents/skills/training-queue/SKILL.md`）で、直接起動しない。比較の指標は 3D 関節・ボール軌道・有効 mask の差。差と、その差を許容するかの判断と根拠を #3095 に記録する。許容できない差があれば原因の切り分けまで行い、直すかどうかの判断が要る場合は `needs_parent` で返す。
- **所要時間**: 入力取得・推論・保存のそれぞれの時間を status.json の history とログから記録する。
- **回収と確認**: SceneResult を WSL へ回収し、`load_scene_result` で読み込み、可視化（既存の可視化の入口）で確認する。可視化の出力は Drive の OUTPUT に置き、パスを記録する。
- **GPU**: #3093 と同じ gpu キューを使う。相手のジョブで PEND になるのは正常で、相手を止めない。
- **後片付け**: 終わったらこのルートの runs・data・ジョブ専用 [local path] と、サーバー上の SMPL-X/H を片付ける。bootstrap した環境は残してよい。

## 進め方

1. 着手時に対象と計画を #3095 にコメントする。
2. skill の手順に不足や誤りがあれば、修正PR（`Closes #3095` を含めてよい。記録だけなら knowledge の記録PRで閉じる）を出す。手順どおりで足りた場合も、結果の記録先として #3095 を閉じる PR を用意する（knowledge-control の記録PRが適切か判断し、理由を書く）。
3. 最終メッセージに、Acceptance ごとの証拠（download-tree の結果JSON、preflight の出力、status.json の要点、Drive 上の成果物のパス、読み込みと可視化の結果、WSL との比較と判断、所要時間）を書いて `done` で返す。
## meiji-ia 共通の前提（親 #3081）

詳細設計は所有者だけが読める文書にあるため、要点をここに書く。親 #3081 の本文（全体方針・合意事項・未決事項）も読むこと。

- **接続**: WSLから `ssh -o BatchMode=yes meiji-ia`（`[local path]` の別名、鍵認証）。ログインシェルは csh なので、複数行の処理は `ssh meiji-ia 'bash -s' <<'EOF' … EOF` で流す。学外からはWindowsのVPN（人間が多要素認証）が必要。接続がタイムアウトする・名前解決できない場合は再試行を繰り返さず、VPNの再接続が必要として `needs_parent` で返す。
- **サーバー**: RHEL 8.10、A100 80GB ×1、ドライバー 570.195.03。CUDA 13.2 の互換ライブラリと Python 3.11 は bootstrap がユーザー領域に置く（#3085）、sudo なし、environment modules・Apptainer なし。`docker` は podman の互換コマンドで、rootless は subuid 未登録のため動かない。LSF 10.1 の `gpu` キュー（ホストあたり1ジョブ）。40コア、メモリ376GB。
- **容量**: ホームは上限1GB（使用約584MB）。環境・キャッシュ・データをホームに置かない。`[local path]`（NFS、27TB）は予告なく消えることがある一時領域。作業ルートは `[local path]`。その下を `checkout/`・`venv/`・`data/`・`runs/`・`opt/`（ツール類）・`cache/` に分ける（詳細設計）。ローカルの `[local path]` は約550GB空き。
- **大学の規則**（2026-12-01、人間が大学に確認）: LSF経由は必須ではない。GPUの占有期間に指定はない（当面は無制限と仮定）。bsub でGPUを排他確保してよい。ストレージ容量に制限はない。外部への転送・SSHでの自動接続などは、ある程度自由に使ってよい。
- **GPUの使い方**: GPUを使う処理は必ず `bsub -q gpu -gpu "num=1:mode=exclusive_process:j_exclusive=yes"` のジョブで行う。ログインしたサーバー上で直接GPUを使わない（`nvidia-smi` の照会は可）。投入前に `nvidia-smi` で他人の使用を確認し、使われていれば割り込まない。GPUジョブは短く区切る（別の子も同じキューを使う）。
- **Drive**: サーバー専用の rclone 設定がサーバーの `[local path]` にある（remote `gdrive:`、プロジェクトの root は `gdrive:tennis_lab`）。この設定の中身を表示・複製・ログ出力しない。issue・PR・ログに token を残さない。サーバーの rclone は bootstrap が `opt/system/bin` に固定版を置く（#3085）。WSL側は既存の tennis-drive skill（`.agents/skills/tennis-drive/`）を使う。
- **公開repo**: issue・PR・コード・コメントに、大学のアカウントID・ユーザー名・サーバーのホスト名とIP・セキュリティ上の弱点（権限設定の不備など）を書かない。`meiji-ia`、`$USER`、`<user>` で表す。
- **人間との連絡**: 人間への質問・依頼は親が行う。必要なら理由と選択肢を最終メッセージに書き、`needs_parent` で返す。

- **skill（#3092、main に merge 済み）**: `.agents/skills/tennis-meiji-ia/` の SKILL.md と references（setup・jobs・recovery・environment）が手順の正本。この子では skill の手順だけで進め、手順の不足や誤りを見つけたら記録し、skill への修正PRを出す（同じPRに混ぜず、修正内容ごとに分けてよい）。
- **Drive の配置（#3088、merge 済み）**: 入力の取得は tennis-drive の `download-tree --manifest-pins`（`manifest-pins.json` が期待値の正本）。新しく Drive に置くものは storage-policy に従う。
- **GPU キューは1枠**: #3093 と #3095 は並行して進む。同じ gpu キューを使うので、相手のジョブが走っていれば自分のジョブは PEND で待つ。待ちは正常で、相手のジョブを止めない。
