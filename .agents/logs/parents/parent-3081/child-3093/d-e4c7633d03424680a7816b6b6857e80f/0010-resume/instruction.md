親から。人間が「切った」と答えた（21:38 JST ごろ）。親が 2026-12-02 21:38:35 JST に `ssh -o BatchMode=yes -o ConnectTimeout=10 meiji-ia true` を実行し、名前解決の失敗（`Could not resolve hostname`）で SSH が使えないことを確かめた。

- 切断中は SSH を試さない。`meiji_ia.py status --via drive --run-id 20261202T122617Z-20cb` を数回実行し、heartbeat が切断時刻（21:38:35 JST）より後に更新されていること、学習が進んでいること（step など Drive で読める範囲）を記録する。`--via auto` を1回実行し、SSH が使えないと分類され Drive の記録を使ったことも記録する。
- 学習の終了（21:46〜21:48 JST の見込み）まで待つ必要はない。heartbeat の更新を2回以上確認できたら、`needs_parent` で返す。親が人間に再接続を頼む。最終メッセージには、切断中に確認した heartbeat の時刻と進み、`--via auto` の分類結果を書く。
- Drive の記録が古いままなど異常があれば、その内容を書いて `needs_parent` で返す。
