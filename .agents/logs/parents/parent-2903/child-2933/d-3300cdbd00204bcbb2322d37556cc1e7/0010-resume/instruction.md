# #2933: 実ホストで見つかった registry の検査の誤判定を直し、最新の main を取り込む

担当親からの続きの指示です。前回のターンの報告（HEAD 74d8a17b2、ready、計測表）は受け取り、内容を確認しました。正式レビューを依頼する前に、次の2点を同じ PR #2951 で直してください。

## 1. 有効化前の state 契約の検査が、registry の書込みと重なると誤って `held` になる

`runtime/state_contract.py` の `_registry` は、`registry.lock` を `LOCK_SH | LOCK_NB` で取得している。そのため、他の親が registry を書いている瞬間に検査すると、`BlockingIOError`（EAGAIN）が `state_incompatible` として扱われる。実ホストの `tl-runtime pin` で起きた（2026-11-30 16:05ごろ。2回目は成功）。
- 影響: `update` の候補の検査も同じ経路なので、世代が `held` になり、600秒後の再検査まで有効化が遅れる（M1）。
- 方針: 検査の上限（120秒）の中で、待ち時間に上限のある共有 lock の取得にする（例: 最大30秒）。時間切れは `state_incompatible` と区別できる理由にし、短い間隔で再検査されるようにする。どちらにするかは、tl-runtime の終了コードの契約と合わせて決める。
- C6 で registry の読込を Rust に移すので、新しい `_registry` の検査の形で直す。
- 回帰試験: registry の排他 lock を持つプロセスがいる間に verify を実行し、lock が外れたら合格することを確かめる。待ちの上限を超えたときの理由コードも確かめる。

補足:
- 実ホストの記録は https://github.com/Motoki0705/tennis-lab/issues/2932#issuecomment-7271356413 （「復旧の手順で見つかった不具合」）にある。
- 目標時間（merge から有効化まで2分以内）は、https://github.com/Motoki0705/tennis-lab/issues/2932#issuecomment-7272590447 で確定した。誤った `held` は、この目標を破る。
- 時間切れの理由コードと、verify の終了コード（0 / 1 / 3 / 4）の対応を決める。Supervisor が、短い間隔で再検査するようにする。決めた契約は `.agents/ops/runtime/README.md` と `native/README.md` の該当する節に、1か所だけ書く。

## 2. 最新の origin/main を取り込む

C7（PR #2986、merge 649c272ee）が merge された。変更は `board/messages.py`・`ops_control/legacy.py` と、board・ops_control・native の README である。C6 の差分と重なる箇所があれば、両方の意図を保って解決する。

## 進め方
- 回帰試験を付けて、関係する試験と pre-commit を通す。
  - agents_ops 全体は `-n 6` 以下で、時間の上限を見て実行する。
  - Rust の試験は `[local path]` で実行する。
- 一時の RUNTIME_HOME での e2e を、新しい HEAD でもう一度通す。世代に `.native/bin/tl-registry` があることと、無いときに明示的に失敗することを確かめる。
- push して、PR 本文（#2951）を更新する。計測の記録の PR #2969 は、数値が変わらなければそのままでよい。
- 返すもの: 完全な HEAD、直した内容と試験名、衝突の一覧、e2e の結果、残る制約。
- ホストの runtime・systemd・メイン checkout は変えない。共有 `.venv` を `uv sync` しない。
