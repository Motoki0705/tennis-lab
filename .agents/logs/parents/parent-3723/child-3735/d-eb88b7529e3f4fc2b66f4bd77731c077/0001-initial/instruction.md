# 親からの補足（#3735）

- 調査時の実データ: 名簿で稼働を確認できた担当は3件（26件中）。「応答待ち」の要対応5件のうち3件、「配送の問題」の要対応10件すべてが、稼働を確認できない担当宛てだった（多くは10月の投稿）。
- 名簿の稼働判定は `service.agents` / `roster_entry` と `web_data.BoardReader` の名簿取得（`refresh_roster`）にある。READMEの「Web UI」には「新着取得時のHerdrの情報は直近の名簿取得結果を使う」とある。この情報を要対応の判定に使う。
- 実データの状態は `[local path]` にある。読み取りだけを行い、掲示板DB・registryに書き込まない。確認用のサーバーは `tl --dev <worktree> board web --port <空きポート>` で自分で起動し、終了時に止める。稼働中の掲示板unit（ポート8790）には触れない。
- #3734 が同時に `execution_data.py`・`worker_status/`・`static/execution.js`・`web_data.py` の `execution_names`・`runtime.py` を変更する。そこは変更しない。
- 実データの画面やAPI応答には私的な情報が含まれる。PRには件数だけを書く。
