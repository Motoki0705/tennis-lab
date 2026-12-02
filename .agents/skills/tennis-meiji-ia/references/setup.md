# 接続・環境構築・コード同期

## WSL から操作する

SSH の別名は `meiji-ia`。鍵認証を使い、学外では人間が Windows の大学 VPN に接続する。
ログインシェルが csh なので、複数行の処理は Bash に標準入力で渡す。

```bash
.venv/bin/python scripts/meiji_ia.py doctor
ssh -o BatchMode=yes meiji-ia 'bash -s' <<'EOF'
set -euo pipefail
root="${TENNIS_MEIJI_IA_ROOT:-/hpc_share/$USER}"
nvidia-smi
git -C "$root/checkout" fetch origin
EOF
```

doctor は名前解決、SSH の TCP ポート、鍵認証、作業ルートの存在と mode 700、
ホームの空きと quota、環境物の照合、LSF の gpu キュー、GPU の計算プロセス、
サーバーからの Drive 書き込みを JSON で返す。`vpn_unavailable` なら VPN 接続を人間に依頼する。
別ルートの診断には `doctor --root <作業ルートの絶対パス>` を使う。

初回構築と環境が消えたときは [実行環境の構築手順](environment.md#構築と再構築) に従い、
完全な commit SHA を指定して CPU キューで bootstrap する。ホームの枠は 1 GB。
作業ディレクトリやツール、キャッシュは作業ルートに置く。ジョブ投入には
`cache/environment-commit` と `cache/environment-inputs` が必要。入力の記録がない旧環境は、
現行スキルを含む commit を指定して別の作業ルートで bootstrap する。

サーバー専用の Drive 設定は `~/.config/tennis-lab/rclone-drive.conf` に mode 600 で置く。
認証と更新は [tennis-drive の認証手順](../../tennis-drive/references/authentication.md) を参照する。

GitHub 上の commit はサーバーの `checkout/` で fetch する。WSL の未 push の commit は、
WSL の作業 worktree からサーバーの checkout に専用 ref を push する。

```bash
# <作業ルート> は SSH 先の絶対パス。
git remote add meiji 'meiji-ia:<作業ルート>/checkout'
branch=$(git branch --show-current)
git push meiji "$branch:refs/heads/wsl/$branch"
```

投入用スクリプトの入った branch をまだ checkout に展開していない場合は、
`git worktree add --detach` で操作用の worktree を用意し、そこから
`submit.sh` を実行する。作業ルートの `checkout/` は環境構築に使った commit を保ち、
コードの同期には fetch または専用 ref への push を使う。公開先 GitHub には
WSL 側から push して PR を作る。サーバーの GitHub 認証は読み取りの範囲に留める。

## サーバー上でエージェントを動かす

人間がサーバー上で CLI を導入・認証した場合は、SSH 内で `screen -S tennis-lab` を開き、
サーバーでの調査やデバッグを続けられる。既存画面は `screen -r tennis-lab` で再接続する。
コード変更は `checkout/.claude/worktrees/<task>` の専用 worktree でコミットする。
GPU を使う検証・学習は [LSF への投入](jobs.md#投入) で行う。

サーバーに `server/<task>` などの branch を作ったら、WSL の作業 worktree で
`git fetch meiji` し、`meiji/server/<task>` の差分と commit を照合して PR の branch に取り込む。
PR、GitHub への書き込み、WSL 固有の queue やストレージ運用は WSL 側で行う。
