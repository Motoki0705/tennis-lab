# 接続

## VPN

```bash
.venv/bin/python scripts/meiji_ia.py vpn connect
```

SSH に届くときは鍵認証だけを確かめ、`started: false` を返す。届かないときは Windows の FortiClient で
「接続」を押し、Chrome に明治大学の共通認証画面が開いたら「Meiji ID 認証」を選ぶ。SSH が通ったときだけ
`ok: true` になる。大学のログインが記憶されていれば20秒ほどで終わる。

ボタンは名前で探す。見えている窓でないと名前を読めないので、画面が消えていれば点け、FortiClient の窓を前に出す。
つながると元の窓に戻る。マウスは動かさない。

前提は、ロックを解除した Windows、標準の場所に入れた日本語版の FortiClient（7.4.3 で確認）と Chrome。
[大学の手順](https://www.meiji.ac.jp/mind/ssl-vpn/)で学生・教員用の外部ブラウザ SSO を設定し、`Meiji VPN` を選んでおく。

つながらなければ `next` に従い、ほかの方法で画面を操作しない。アカウントの選択、パスワードの入力、承認は代行しない。
大学のログインの期限が切れていると `vpn_login_required` になる。本人にログインや接続を頼んだら、次のコマンドを
バックグラウンドで実行する。つながった時点で終わる（既定の上限は60分）。

```bash
.venv/bin/python scripts/meiji_ia.py vpn wait
```

`started: true` で始めた接続と、今回の依頼で本人が始めた接続は、SSH を使う作業がほかにないことを確かめてから切る。
`started: false` のときや、誰が始めたか分からないときは切らない。`status`・`wait`・`logs`・`fetch`・`usage` は
VPN がなくても Drive の記録で動く。

```bash
.venv/bin/python scripts/meiji_ia.py vpn disconnect
```

## SSH

`~/.ssh/config` に別名 `meiji-ia` を作り、鍵認証を設定する。CLI にない操作だけを直接実行する。
ログイン shell が csh なので、複数行の処理は標準入力で Bash に渡す。

```bash
ssh -o BatchMode=yes meiji-ia 'bash -s' <<'EOS'
set -euo pipefail
bjobs -u all -q gpu
EOS
```

ホームの容量は約1 GB しかない。ファイルは作業ルートに置く。

## サーバー上で作業する

人間がサーバーに CLI を入れて認証した場合は、SSH の中で `screen -S tennis-lab bash` を開き、エージェントに調査や
デバッグをさせられる。戻るときは `screen -r tennis-lab`。コードは作業ルートの `checkout/.claude/worktrees/<task>` で
変更し、`server/<task>` ブランチに commit する。GPU を使う処理は、その worktree の [`submit.sh`](jobs.md#投入) で投入する。

Bash でジョブと同じ `python` を使うには、環境を読み込み、worktree の `src` を先頭に加える。

```bash
export TENNIS_MEIJI_IA_ROOT="/hpc_share/$USER/<作業ルート>"
source "$TENNIS_MEIJI_IA_ROOT/checkout/.agents/skills/tennis-meiji-ia/scripts/remote/env.sh" --job
cd "$TENNIS_MEIJI_IA_ROOT/checkout/.claude/worktrees/<task>"
export PYTHONPATH="$PWD:$PYTHONPATH"
```

commit は WSL の worktree から受け渡しする。

```bash
git remote add meiji 'meiji-ia:/hpc_share/<user>/<作業ルート>/checkout'
# サーバーで作った commit を受け取る。差分を確かめてから PR に入れる
git fetch meiji
# GitHub に出していない commit を送る。サーバーで worktree に展開し、その中の submit.sh で投入する
git push meiji "$branch:refs/heads/wsl/$branch"
```

## サーバーの Drive 設定

サーバー専用の設定を `~/.config/tennis-lab/rclone-drive.conf` に mode 600 で置く。認証と更新は
[tennis-drive の認証手順](../../tennis-drive/references/authentication.md)に従う。
