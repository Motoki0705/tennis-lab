# 担当: #3082 board DB の schema を上げる版でも、runtime の世代切替が止まらないようにする

## 方針（親の判断）
- **検査は共有DBを変えない。**
  - private なコピーを、候補世代の通常のmigration経路（`board.storage.Store` の書込みでの移行）で移行し、そのあと候補世代の読み取りで検査する。
  - コピーの取得は、今の `_board` と同じ安定コピー（DBとWALのsignature照合）を使う。
- **移行できないDBは保留する。** 未知の新しいversion・破損・migrationの例外は `state_incompatible` とし、理由を `tl-runtime status` に出す。例外の本文に private なパスが入る場合は、出さない。
- **切替後の共有DBの移行の経路は、1つに決める。**
  - 推奨は、世代の有効化の一部として、候補世代のコードで共有DBを移行する方法。この場合、有効化の順序（移行→切替→常駐serviceの再起動）と、移行の失敗時に切替を止めることを実装・文書で一致させる。
  - 有効化の仕組みが、移行を入れられない構造なら、明示の1操作を用意し、その理由をPRに書く。
  - どちらの場合も、旧世代のCLIとWebが新schemaを開けない期間を、文書に書く。
  - 有効化の経路は `.agents/ops/runtime/` と `.agents/ops/native/README.md#常駐serviceの入替え` を読んで決める。
- `.agents/ops/board/README.md`「共有DBをv7へ切り替える」は、次のschema更新でも使える一般手順に直す。v7固有の値は例として残してよい。
- 再現テストは、一時の state root で次の手順にする。
  1. 旧 `MIGRATIONS` までで作ったDB（今の6→7と同じ形）を用意する。
  2. 新schemaの候補で `runtime update` まで通す。
  3. 一時のgit repoと世代のfixtureは、`tests/e2e/agents_ops/` の既存の runtime テストに合わせる。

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
