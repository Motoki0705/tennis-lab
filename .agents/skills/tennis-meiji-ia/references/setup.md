# 接続・環境構築・コード同期

## VPN

WSL から SSH を使う作業の開始時に、親または担当ワーカーの一方が次を実行する。
共通ランナーでワーカーに任せる場合も同じコマンドを使い、結果の `started` をリードに返す。

```bash
.venv/bin/python scripts/meiji_ia.py vpn connect
```

SSH の別名 `meiji-ia` と鍵認証を事前に設定する。SSH ポートに到達できる場合は
鍵認証だけを確認する。到達できない場合は Windows の FortiClient で「接続」を押し、
前面の Chrome で明治大学の共通認証画面が開いたら「Meiji ID 認証」を一度選ぶ。
SSH で `true` が成功したときだけ `ok: true` を返す。続けて下の `doctor` でサーバーを診断する。

- 動作確認環境はロック解除済みの Windows、標準のインストール先にある日本語版
  FortiClient 7.4.3 と Chrome。[大学の手順](https://www.meiji.ac.jp/mind/ssl-vpn/)に従い
  学生・教員用の外部ブラウザ SSO を設定し、`Meiji VPN` を選択しておく。
  操作中は対象の画面を動かさない。公式 Computer Use プラグインは不要。
- `vpn_profile_mismatch`、`vpn_window_mismatch` などの場合は操作を止める。
  接続先、表示倍率やボタンの表示が確認時と違う場合も、座標での再試行をしない。
  `vpn_busy` なら先行する操作の完了を待つ。既存の接続は切り替えない。
- `vpn_auth_or_connection_pending` は約 35 秒で接続を確認できなかった状態。
  本人のログインや多要素認証が必要ならユーザーに画面での操作を依頼する。
  アカウント選択、パスワード入力、承認は代行しない。タイムアウトや操作後の失敗でも
  接続が残る場合がある。再クリックせず画面を確認し、接続後に `doctor` を使う。
- `started: false` は既存の経路を使ったので切断しない。`ssh_unavailable` は SSH、
  `vpn_route_unavailable` は WSL の名前解決と経路を確認する。
- VPN 切り替え時にワーカーからの報告が途切れたら、親は共通ランナーの実行記録で
  `vpn connect` の終了コードと JSON を確認する。接続を再試行せず `doctor` で疎通を確かめる。

今回開始した接続（`started: true`、または本人認証後に今回の接続と確認できたもの）は、
失敗時も含め SSH の利用終了時に他の作業が使っていないことを確認して次で切断する。
接続元が不明な場合は切断しない。以降の監視は `status --via drive` で行える。

```bash
.venv/bin/python scripts/meiji_ia.py vpn disconnect
```

## WSL から操作する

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
サーバーからの Drive 書き込みを JSON で返す。`vpn_unavailable` なら [VPN](#vpn) を確認する。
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
