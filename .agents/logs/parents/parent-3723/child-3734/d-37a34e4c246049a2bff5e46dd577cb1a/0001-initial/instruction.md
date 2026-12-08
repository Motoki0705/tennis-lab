# 親からの補足（#3734）

親issue #3723 の「現状の調査結果」に計測値がある。以下は調査時の手順と、Issueに書いていない事実。

## 調査時のプロファイル（`collect_status(github=False)`、cProfile付きで103秒）

- `worker_status/safety.py` の `Guard.check` → `visit` 内の `any(secret in item for secret in self.private)`: 累積約68秒。`self.private` は5,479件（長さ8〜96、中央値32）。`check` の呼出しは17,238回、文字列の走査は約37万回。
- `collector.py` の `registry(store)`: 53回呼ばれ累積約24秒。`dict(store.parents)` が全91行を1行ずつ読む（`parent/state.py` の `__getitem__` → `registry_native.request`、1行約5ミリ秒）。
- `records.inspect_run` 165回: 累積約29秒。大半は `Guard.text` 経由の同じ照合。JSONの `loads` は約12秒（32,850回）。
- 掲示板側は `board.safety.public`（累積約7秒）と `web_data.execution_names` の会話ログ読取りが加わる。`runtime.sessions` も `registry(env)` を2回読む。
- 試した範囲では、1.39 MBの連結文字列に対して5,479件を `in` で順に調べると約1秒、同じ集合を単純な `|` の正規表現にすると約6秒だった。照合方法の選定は任せるが、合否が変わらないことが条件。

## 開発起動

- `collect_status` を直接呼ぶ計測は、`TL_RUNTIME_ROOT`（コードのroot）・`TL_REPO_ROOT`・`TL_RUNTIME_HOME` の3変数を設定した開発起動か、`tl --dev <worktree> worker-status` を使う。
- 実データの状態は `[local path]` にある。読み取りだけを行う。registry・run記録・掲示板DBに書き込まない。
- 稼働中の掲示板unit（ポート8790）と他の親・workerのプロセスには触れない。計測用のサーバーは自分で起動した空きポートのものだけを使い、終了時に止める。

## 画面の確認

- Playwrightは `NODE_PATH=<repo>[local path]` で `require("playwright")` できる（Chromiumは導入済み）。
- 実データの画面にはセッション題名などの私的な情報が写る。スクリーンショットはrepoとPRに入れず、worktree外の保存先のパスだけを最終報告に書く。

## 並行する作業

- #3735 が同時に `web_data.py` の要対応の判定（`_waiting_attention`・`_delivery_attention`・`web_post_view`・カーソル）と `static/app.js` を変更する。そこは変更しない。
- #3736 がこのPRのmerge後に `static/execution.js` を作り直す。このタスクでは画面の構成を変えず、取得の制御（打ち切り・重なり・Herdrの毎回の読み直しに伴う変更）だけを直す。
