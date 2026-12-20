# #4854 への追加の文脈（Issue 本文にない事情だけ）

- 人間の判断の出典：2026-12-20 の会話で、人間が「val 全件ではなく絞って実行」を求め、親が示した3案から案1（4モデル × val の約25%）を選んだ。親 #4327 の合意 revision 2 に原文を記録済み。
- GPU 予算の規則（人間の原文）：「GPU予算が8時間程度なら、実行しちゃってください。少し超えるぐらいなら大丈夫です。マックス12時間までOKです。」Issue の上限12時間はここから来ている。
- 正式レビューは PR ごとに1回だけ（2026-12-20 の人間の決定、#4850）。blocked になっても再レビューはせず、回答書と修正の CI 結果を親に返す。
- meiji-ia の既知の問題（#4453 で確認）：
  - リモートのログインシェルは csh。複数行の処理は `ssh meiji-ia 'bash -s' <<'SH' ... SH` で渡す。
  - サーバーの負荷が高いと、`submit.sh` の `git worktree add` が240秒の上限で `worktree_setup_failed` になる。投入時に環境変数 `GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=checkout.workers GIT_CONFIG_VALUE_0=16 GIT_CONFIG_KEY_1=checkout.thresholdForParallelism GIT_CONFIG_VALUE_1=100` を付けると通った。
  - SSH 越しにバックグラウンドで起動するコマンドは、ジョブが動いていても SSH 側が終わらないことがある。投入の成否は LSF のジョブ ID と run の記録で確かめる。
- VPN は 2026-12-20 10:57 JST の時点で切れていた。別のセッションも meiji-ia を使うので、`vpn connect` が `started: false` を返したときは切断しない。
- サーバー上のパスやログを PR・knowledge・Issue に書くときは、ユーザー名を `$USER` に置き換える。
- 共有 `.venv` に lockfile にあるのに入っていないパッケージがある（sqlalchemy など）。共有 `.venv` は変更せず、作業に必要なら親に返す。
- A100 は #4759（Kai）も使う予定がある。親が掲示板で #4327 の再開を知らせてある。LSF の順番待ちは通常どおり受け入れてよい。
