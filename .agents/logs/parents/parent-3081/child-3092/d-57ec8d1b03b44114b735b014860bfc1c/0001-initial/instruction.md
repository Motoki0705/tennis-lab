# #3092 tennis-meiji-ia skill を実装する

担当: #3092。issue 本文の範囲と Acceptance に従う。依存先 #3085（実行環境、PR #3120 merge 済み）と #3087（LSF・I/O、PR #3104 merge 済み）は完了している。main にある `.agents/skills/tennis-meiji-ia/`（`references/environment.md`、`scripts/remote/bootstrap.sh`・`env.sh`・`build-constraints.txt`）を土台にし、skill の残りを作る。

## 詳細設計の要点（所有者だけが読める設計書から親が抜粋。正本は親）

全体: サーバー上のものは GitHub・Drive・公式配布元から作り直せるようにし、サーバーにしかない状態は Drive 保存前の短い間の成果物だけにする。VPN が要るのは SSH 操作とコード同期・投入だけで、実行・Drive 同期・監視は VPN なしで続く。

**投入（submit.sh）**: `submit.sh --session <名前> --commit <sha> [--issue N] --cpus 8 --mem 64G --gpu-wait 15m -- <コマンド>`。
- run-id は `<UTC時刻>-<4桁hex>`。`runs/<run-id>[local path]` に commit の detached worktree を作る（実行中のコードを固定するため。共有 checkout を編集・pull してもジョブに影響しない）。commit が無ければ投入しない。
- `runs/<run-id>[local path]` に status.json（state=submitted）と command.sh を書く。
- `bsub -q gpu -gpu "num=1:mode=exclusive_process:j_exclusive=yes" -n <cpus> -R "span[hosts=1] rusage[mem=<MB>]" -J tl-<run-id> -o record/lsf.%J.out -e record/lsf.%J.err` で lsf_job.sh を投入し、LSF のジョブIDを status.json に記録する。CPU は既定8・上限16、メモリは既定64GB（cgroup の強制はないので申告を守る）。
- コードの受け渡し: GitHub にあればサーバーで `git fetch origin`。未 push なら WSL から `git push meiji <branch>:refs/heads/wsl/<branch>`（WSL 側に `git remote add meiji meiji-ia:<作業ルート>[local path]`）。サーバーには GitHub の書き込み権限を置かない。

**開始前の判定（lsf_job.sh）**: `env.sh --job` を source した後、次の順に確かめ、1つでも失敗したら理由を記録して終了する: Drive の運用記録先へ書けること → GPU が空いていること → 入力ファイルがそろっていること（件数とサイズ。全ハッシュ照合は任意）→ `torch.cuda.is_available()` と GPU 名。
- GPU 使用中の判定: 自分以外の計算プロセスがある / 使用メモリが 2 GiB を超える / 直近3回の使用率がすべて 10% を超える、のどれか。60秒ごとに再判定し、最大 `--gpu-wait`（既定15分）待つ。解消しなければ state=gpu_busy、終了コード75。自動の再投入はしない。他人のプロセスは止めない。
- 実行中は60秒ごとに使用率・メモリ・電力・計算プロセスを `record/gpu.csv` に記録し、他人のプロセスが現れたら status.json の warnings に残す（止めない）。

**実行と終了**: コマンドを前面で実行し、並行して60秒ごとに heartbeat を更新して `record/` を Drive の `operations/meiji-ia/<session>[local path]<run-id>[local path]` へ同期する。checkpoint は training runner の `run.artifact_store`（rclone）が保存直後に Drive の outputs へ送る（既存の仕組みを使う）。
- `completed` は Drive への最終保存を確認した場合だけ。Drive 保存の失敗が10分続いたら state=failed（reason=drive_save_failed）でジョブを止め、サーバー内だけの成果を成功扱いしない。
- bkill で止められたら cancelled として同じ終了処理をする。終了時にログと status.json を最後に Drive へ保存し、一時ディレクトリを消す。
- 片付け: Drive への保存を確認したら `cleanup.sh <run-id>` で `runs/<run-id>[local path]` を消す。入力データは使い終えたら消す。

**status.json（schema_version 1）**: run_id、session、provider、issue（provider・session・issue は training-queue と同じ意味）、lsf_job_id、git（commit、ブランチ名、uv.lock のハッシュ）、command、resources（CPU数、メモリ申告、GPU待ち上限）、state と history（状態と時刻の列）、heartbeat_at、gpu（開始前判定の結果、他人のプロセスの検知回数、ピークメモリ）、outputs（Drive の outputs パスと最後に保存できた時刻）、exit_code、ended_at、reason（drive_unwritable、gpu_busy、inputs_missing、drive_save_failed など）、warnings。
- state: submitted・preflight・running・finalizing・completed・failed・gpu_busy・cancelled。unknown は書かれる状態ではなく、heartbeat が10分以上古いときに status 表示だけで使う。
- failed・gpu_busy・cancelled のどれで終わっても、再開は Drive の checkpoint から行う。

**WSL 側 CLI `scripts/meiji_ia.py`（標準ライブラリのみ、JSON 出力）**:
- `doctor`: VPN（名前解決と TCP 22）、SSH、作業ルートの存在と mode 700、ホームの空き、opt のツールと env.sh の照合、LSF の gpu キュー、GPU 上の他人のプロセス、サーバーから Drive への書き込み。VPN がなければその旨を分類して返す。
- `status [--run-id] [--via ssh|drive|auto]`: 自分の LSF ジョブと各 run の state、heartbeat の古さ、ログ末尾。SSH できなければ（auto）Drive の status.json を読み、heartbeat の鮮度を判定する。
- 具体的な操作は SSH でターミナルを直接たたく前提。CLI を汎用の実験管理に広げない。

**復旧（references/recovery）**: 復旧は常に「bootstrap で環境を作り直す → 入力を Drive から取り直す → Drive の checkpoint から再開する」の同じ手順。事象ごとの検知と対応: 作業ルート消失（doctor）、学習中の入力・出力消失（I/O エラーで failed → 再開を attempt として記録）、venv・opt の消失（env.sh --job の照合で失敗 → bootstrap 再実行）、VPN 切断（学習は継続、Drive で監視）、他人の GPU 使用、Drive 保存失敗・token 失効（WSL で再認証してサーバーのホームへ置き直すのは人間）、サーバー再起動や LSF による停止（bjobs が EXIT または heartbeat が古い）。

**エージェントの作業形態**: A（WSL 上、普段の開発と投入。`ssh meiji-ia 'bash -s' <<'EOF'` で流す）と B（meiji-ia 上、`screen` 内でエージェント CLI を動かし、長い学習の見守りとサーバー上のデバッグ。サーバーの `.claude/worktrees/<task>` で commit し、WSL が `git fetch meiji` で受け取って PR にする。GitHub への push・PR 作成と WSL 専用の運用はできない）。B の手順は文書化までとし、サーバーへのエージェント CLI の導入と認証情報の配置はしない（人間の作業）。

**既存文書への変更**: AGENTS.md「学習の実行」に「meiji-ia ではこの skill の LSF 経由」を1行足す。knowledge-control に、Colab と同じく Drive の運用記録から run を登録する経路を足す。tennis-drive の storage-policy は変えない（実行先名 meiji-ia は既存の `operations/<executor>[local path]` 規約に収まる）。

## 子の結果から決まっている前提

- **環境（#3085）**: 作業ルート（既定 `[local path]`、`TENNIS_MEIJI_IA_ROOT` で変更可）に `checkout/`・`venv/`・`opt/`・`cache/`・`data/`・`runs/`。bootstrap は完全な commit SHA を受け取り冪等。`env.sh --job` は構築時に記録した成果物22件の SHA-256 と照合し、合わなければ失敗する。rclone・ffmpeg は `opt/system/bin` に固定版がある。
- **親の判断（環境と run の commit）**: 設計書は「uv.lock のハッシュごとの venv」だったが、#3085 は「1ルート＝1環境（bootstrap した commit の lock と拡張）」を採った。これに合わせ、submit.sh は run の commit の `uv.lock`（と CUDA 拡張のビルド入力）がルートの環境と一致することを確かめ、違えば投入を拒否して「別ルートで bootstrap する」よう案内する。静かに古い環境で動かさない。
- **必ず確かめること**: venv には repo が editable で入っており、`checkout/` を指している。`runs/<run-id>[local path]` で実行したときに、run の worktree のコードではなく `checkout/` のコードが import されると、実行中のコードの固定が成り立たない。どちらが import されるかを実機で確かめ、run の worktree のコードが使われる仕組みにしてテストで固定する。
- **LSF（#3087）**: 排他指定で GPU の compute mode が Exclusive_Process に切り替わり、終了後に戻る。ジョブ内の `CUDA_VISIBLE_DEVICES=0`。2本目は PEND（理由 `ngpus_physical`）。bkill は SIGINT → 約9秒後に SIGTERM → 約18秒後に SIGKILL（`JOB_TERMINATE_INTERVAL=10`）。lsf_job.sh は INT と TERM を trap し、終了処理を1回だけ行い、SIGKILL までの約18秒に収まるよう大きな最終同期をしない（成果物は実行中に逐次送っておく）。
- **I/O（#3087）**: `[local path]`（ローカル XFS）の読み出しは NFS の3.5〜5.8倍。Drive は大きいファイルで 11/14 MB/s、小さいファイルは 0.15/0.35 MB/s。既定は「Drive が正本、ジョブ開始時に入力をジョブ専用の `[local path]` へ取得、小さいファイルが多いデータはアーカイブで取得」。終了時に `[local path]` の取得先を消す。
- **Drive（#3088）**: 入力の取得は tennis-drive の `drive.py download-tree --manifest-pins`（repo の `manifest-pins.json` を正本とする期待 SHA-256 で sidecar を照合）。PR #3100 で merge 待ち。手順は tennis-drive の文書を参照し、skill に複製しない。入力の Drive パスは引数で受け取る。サーバーの Drive 設定は `[local path]`。

## 進め方

1. base は main。PR #3100 が merge されたら取り込む（`manifest-pins` を参照する箇所）。
2. テストは設計してから書く。bsub・bjobs・bkill・nvidia-smi・rclone・ssh の代役を PATH に置いた pytest で、Acceptance の各項目（正常終了、gpu_busy と待機後の解消、2 GiB・使用率・他人のプロセスの判定、Drive 保存失敗で failed、bkill で cancelled と終了処理1回、doctor と status --via drive の VPN 有無）を確かめる。
3. 実機の小さな確認（VPN 接続中のみ）: submit.sh で短いコマンド（torch の行列積と数十秒の sleep 程度）を投入し、status.json の遷移、Drive への同期（`operations/meiji-ia/_smoke-3092/` など試験用の session 名）、`meiji_ia.py status --via ssh` と `--via drive` の表示、bkill での cancelled を確かめる。終わったら試験用の run と Drive の試験用フォルダを片付ける。GPU が他人に使われていたら割り込まず、結果を待つか後回しにする。実データの学習は #3093 で行う。
4. 結果を #3092 にコメントし、ローカル検証・pre-commit・push 前の規約テストを通して ready PR（`Closes #3092`）を作る。PR 本文に Acceptance ごとの証拠を書く。
5. 最終メッセージに PR 番号・完全な HEAD・検証結果、#3093（小規模学習と復旧訓練）・#3095（Tennis Scene E2E）が前提にすべき事実を書いて `done` で返す。設計の判断で親の確認が要る点があれば、理由と選択肢を書いて `needs_parent` で返す。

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
