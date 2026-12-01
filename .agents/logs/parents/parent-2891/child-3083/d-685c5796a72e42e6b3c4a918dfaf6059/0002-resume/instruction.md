# PR #3086 正式レビュー round 1 の major 1件への対応（親の指示）

レビュー対象HEAD: 9d791c19d62355dc5c7b1e5f36566b3fa4b4d44b。指摘は採用する。親がコードで確認した。

## 指摘: 配送準備の例外で監視が中断し、未送信の再試行が失われる
1. `ci_watch/notify.py` の `notify()` 冒頭の `ParentStore(directory(env).parent / "parent-sessions")` が、例外の分類の外にある。
   - `XDG_STATE_HOME` が相対パスなどで `directory(env)` が `BoardError` を送出すると、例外がCLIまで伝わり、`last_poll` が更新されない。
   - 統合前は、新規通知を `parent_registry_unavailable`、保存済みの再試行対象を `(route_unavailable, True)` として記録し、監視を続けた。
2. `_deliver` の `generation = target["generation"]` などの保存済み宛先の読み取りが、`deliver_result` の例外処理の外にある。
   - 値が欠けると、`notify()` が直前に保存した `notification_uncertain`・再試行不可の状態のまま `KeyError` で止まる。
   - その結果、未送信なのに再試行されない。

## 直し方（方針）
- 統合前と同じ分類に戻す。
  - 新規通知で registry の初期化・宛先決定に失敗した場合は `parent_registry_unavailable`。
  - 保存済みの再試行対象で、送信の前に失敗した場合（registryの初期化、保存済み宛先の欠損・型の不正、keyや本文の準備）は `(route_unavailable, True)`。
  - 送信を試みた後の不明は、従来どおり `(notification_uncertain, False)`。
- 宛先ごとの失敗で `notify()` 全体を止めない。監視は続き、`last_poll` が更新される。
- 例外の本文は保存・表示しない（privateな経路を含みうるため）。
- 共通経路（`board/parent_bells.py`）の既存の呼び出し元の挙動は変えない。

## 回帰テスト（追加する）
- 絶対パスの `--state-dir` と相対パスの `XDG_STATE_HOME` で、次を確かめる。
  - 新規通知が `parent_registry_unavailable` になる。
  - 保存済みの再試行対象が `(route_unavailable, True)` になる。
  - 監視が続き、`last_poll` が進む。
- 保存済みの再試行対象で `generation`（または `owner`・`engine`・`parent`）が欠けている場合に、次を確かめる。
  - `notification_uncertain` に固定されず、`(route_unavailable, True)` で残る。
  - 他の宛先の配送は続く。

## 返すもの
修正を同じbranchにpushし、ready PRの完全HEADと検証結果を返す。PR CIの完了前に `done` を返す。
