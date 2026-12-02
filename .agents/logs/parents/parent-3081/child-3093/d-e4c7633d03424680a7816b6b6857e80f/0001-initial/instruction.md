# #3093 小規模学習で投入・監視・回収と復旧訓練を通す

担当: #3093。issue 本文の範囲と Acceptance に従う。依存先 #3092（skill、PR #3166）と #3088（Drive 配置、PR #3100）は merge 済み。

## 親の決定

- **作業ルートを分ける**: `TENNIS_MEIJI_IA_ROOT=[local path]` を使い、main の commit で bootstrap する。復旧訓練で runs と data を消すため、#3095（別ルート）や既存の既定ルートには触れない。消すのはこのルートの `runs/`・`data/` と、ジョブ専用の `[local path]` の取得先だけ。
- **学習の題材**: GPU 30分未満で、checkpoint を数回 Drive へ保存できる小さな学習。#3088 で manifest を固定した学習データ（合成コート B00 `data/synthetic_data_generation/scenes/B00/datasets/court/`、または TennisCourtDetector-v1 `data/court_detection/tennis_court_detector-v1/`）を使う court_detection を第一候補とする。対象タスク・設定・選んだ理由を着手時に #3093 へ記録する。checkpoint の保存間隔は、消去で失う進みを測れるよう短めにする。
- **VPN の切断は人間が行う**: VPN の切断・再接続（多要素認証）は人間の作業。学習が running になり Drive の heartbeat を確認できたら、次の段階を最終メッセージに書いて `needs_parent` で返す（wait は不要。学習は走り続ける）: 「VPN を切ってよい状態になった。切断後に再開されたら `meiji_ia.py status --via drive` を実行する」。親が人間に切断を依頼し、切断を確かめてから再開する。切断中の確認が終わったら、再接続を依頼するため再び `needs_parent` で返す。切断中は SSH を試さない（`--via drive` と `--via auto` の分類だけを記録する）。
- **復旧訓練**: VPN 接続中に、学習の途中（checkpoint が1回以上 Drive に保存された後）で、このルートの `runs/` と `data/` を消す。ジョブが I/O エラーなどで failed になることを確かめ、skill の recovery 手順（bootstrap の確認 → 入力の再取得 → Drive の照合済み checkpoint から `--resume-of` で再開）で続きを実行し、completed まで通す。消去の時刻、最後に Drive に保存された step、再開した step、失った step 数を記録する。消去は自分のルートだけに限る。
- **checkpoint 保存の観察**: PR #3166 のレビューで、学習の checkpoint は共通の ArtifactStore が再試行なしで保存し、失敗すれば即 command_failed になる設計のままにした。この学習で一時的な保存失敗が起きたかを記録する（起きなければ「起きなかった」と記録）。
- **回収と登録**: checkpoint とログを Drive から WSL へ回収し、SHA-256 などで照合する。run を knowledge-control の meiji-ia の経路で登録する（記録PR）。
- **後片付け**: 終わったら、このルートの runs・data・ジョブ専用 [local path] を片付ける。bootstrap した環境は残してよい。WSL に回収したファイルは knowledge 登録に必要なものだけ残す。

## 進め方

1. 着手時に題材と計画を #3093 にコメントする。
2. 投入 → running と heartbeat の確認 → `needs_parent`（VPN 切断）→ 切断中の確認 → `needs_parent`（再接続）→ 復旧訓練 → completed → 回収 → knowledge 登録、の順に進める。学習が早く終わって切断中の確認が間に合わない場合は、2本目の run で確かめてよい。
3. skill の手順に不足や誤りがあれば、修正PR（`Refs #3093`）を出す。#3093 を閉じる PR は knowledge の記録PR（`Closes #3093`）にする。
4. 最終メッセージに、Acceptance ごとの証拠（submit のコマンド、status.json の要点、Drive 上の成果物のパス、切断中の status 出力、消去と再開の記録、回収と照合の結果、記録PR）を書く。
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
