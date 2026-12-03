# #3085 A100・CUDA・LSFで動く再現可能な実行環境を作る

担当: #3085。issue本文の範囲と Acceptance に従う。

進め方:

1. 着手時に、検証対象（torch、repoのCUDA拡張、Tennis Scene 標準パイプラインと小規模学習が使う外部依存）の一覧を #3085 にコメントする。Tennis Scene は `src/tennis_scene/README.md` と `docs/installation/README.ja.md` から洗い出す。
2. 管理者の作業が要らない方式を先に試す。uv（公式バイナリを `[local path]` へ）で Python と repo の lock どおりの環境を作り、CUDA 13 系の torch をドライバー 570 で動かすために、NVIDIAの rhel8 リポジトリの `cuda-compat-13-*` をユーザー領域へ展開して試す。CUDA拡張のビルドに要る nvcc なども、管理者の作業なしで用意できるかを確かめる。
3. 2 が通らなければ、代わりの案（サーバー用にCUDA 12.8版 torch の lock を別に持つ、管理者にドライバー更新やコンテナの許可を依頼する、など）を比べ、試したコマンド・エラーとあわせて `needs_parent` で返す。repo の `pyproject.toml`・`uv.lock` を変える場合は、全環境に影響するため、先に親へ返して判断を待つ。
4. GPUの検証はLSFの `gpu` キューのジョブで行う。環境の構築（ダウンロード・ビルド）は長くかかるため、サーバー上でバックグラウンド実行するか、LSFの `cpu` キューのジョブにする。WSL側でSSHを長時間つないだまま待たない。
5. 空の作業ルートから作り直せることを確かめる。通常の作業ルートとは別の場所（例: `[local path]`）で、commit を指定した1つの手順で作り直し、所要時間を記録してから消す。

成果物（PR）:

- 環境構築の手順を `.agents/skills/tennis-meiji-ia/scripts/remote/bootstrap.sh`（環境の構築部分、冪等、WSLから標準入力で流せる）と `env.sh`（ジョブが読み込む環境変数）として置く。skill の他の部分（SKILL.md、投入・監視スクリプト、WSL側CLI）は #3092 が作る。repo の検査が SKILL.md を要求する場合だけ、最小限のものを置き、#3092 が書き足すことを明記する。
- 採った方式・比べた候補・採らなかった理由・所要時間を `.agents/skills/tennis-meiji-ia/references/environment.md` に書く（ac-2「方式と根拠が skill に記録されている」の証拠）。
- スクリプトに見合うテストを [tests README](tests/README.md#テスト作成方針) に沿って設計する（例: 冪等性、作業ルートの外を触らないこと）。
- 各 Acceptance の証拠（ジョブの出力、作り直しのログ）を #3085 にコメントし、PRから参照する。

ready PR を作り、PR番号・完全なHEAD・検証結果を報告して `done` で返す。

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
