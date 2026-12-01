# 担当: #3083 main CI 失敗の通知を、board の共通の配送経路から親へ届ける

## 方針（親の判断）
- **配送の実体は `board/parent_bells.py` の1か所にする。** `ci_watch/notify.py` の `_deliver` から、担当の照合・受信側の確認・engine別の送信・結果の分類を取り除き、共通経路を呼ぶ。
- **担当の照合の表現**
  - `ci_watch` のstateは、生のsession識別子を持たず `owner_token` を持つ。これは今のまま保つ。
  - 共通経路に、`owner_token` で照合する入口を足すか、`ci_watch` が配送の直前にregistryから現在のsessionを引いてtokenを照合するかは、実装者が選ぶ。
  - どちらの場合も、照合が1回の `ownership_fence` の中で完結し、照合と送信の間に担当が替わる隙間を作らない。
- **結果の分類の差を、共通経路の側でそろえる。**
  - `ci_watch` は `(state, retryable)` を保存している。`parent_bells.deliver` は state だけを返す。
  - 再試行の判断に必要な情報を、共通経路から失わずに返す。
  - 他の利用者（`review/progression_notify.py`、`parent/worker_notifications.py`）の結果は変えない。変わる場合は、理由とテストをPRに書く。
- **共通経路に合わせて変える点**
  - 共有registryの確認（`shared_registry`）と `source` の付与は、`ci_watch` にも適用する。
  - `source` の値は、既存の命名に合わせて決める。
- **`ci_watch` に残すもの**
  - 公開可否の検査（`public`）
  - 本文
  - 宛先の決定
  - receipt
- 統合前の版が保存した、未配送・再試行待ちの通知を読めるようにする。旧形式のstateを使うテストを入れる。

## 返すもの
ready PRの番号・完全なHEAD・検証結果。PR CIの完了前に `done` を返す。

## 親（#2891）からの共通の指示

- 親issue #2891「親ワークフロー律速」の子を実装する。最初に担当issue（`gh issue view <番号>`）を読む。
- 人間の合意（2026-12-01、revision 4）: 追加の子2件を、担当issueの本文どおりに実装する。担当issueの「対象外」の範囲は扱わない。
- 兄弟の子が並行して実装中。担当外の領域は、必要最小限の変更にとどめ、PR本文に理由を書く。
  - runtime の世代検証での board DB の schema 移行（runtime/state_contract.py、board/README.md の切替手順）
  - main CI 通知の配送の統合（ci_watch/notify.py、board/parent_bells.py）
- 禁止事項
  - 共有 `.venv` の `uv sync`
  - メインcheckout（[local path]）の変更
  - systemd unitの有効化・起動・停止
  - 実運用の runtime・state（[local path] 配下）の変更。退避済みのDBを含め、実stateのDBは開かない。
  - 実運用の親CLIの書き込み操作
  
  テストは一時ディレクトリのstateで行う。
- 静かなフォールバックを作らない。失敗・未配送・不明は、理由つきで記録・表示する。
- 受入条件のうち「実運用」「実DBのコピー」の項目は、merge後に親が行う。PRには手順を用意し、未実施と書く。
- push前に、変更に関係する規約テストも実行する。対象は `tests/e2e/development/` の文書・CLI境界・architecture boundaries・ライブラリのmain guardなど。
- PRの作り方
  - 本文は日本語で書き、`Closes #<担当issue>` を書く。
  - 受入条件ごとに証拠（テスト名・計測値）を示す。
  - READMEなどの文書は、AGENTS.md の住み分けに従って更新する。同じことを2か所に書かない。
- 報告にsession ID・個人のパス・トークンを書かない。
