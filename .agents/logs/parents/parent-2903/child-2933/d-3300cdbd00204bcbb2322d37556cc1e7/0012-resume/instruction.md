# #2933: 正式レビューの major 3件を直す

担当親からの続きの指示です。PR #2951（head 95a5aa40e）の正式レビュー（run parent-2903-6955b8d5a51c46f9a7bc181f513eeaf9）で、major が3件出ました。担当親は、3件とも妥当と判断しました。指摘の全文は次のとおりです。

### 未完了の expiry journal を別の親の更新で復旧不能にする

実行検証で、索引と本体の所有者が不一致の v2 を旧 Store が `registry_mismatch` で拒否し、新 `tl-registry` の `load` は索引を返すことを確認しました。書込みと復旧への影響は静的な推論です。旧世代の期限切れ処理が親Aの本体を `released` に置換した直後、`active` のままの索引を更新する前に中断すると、journal が残ります。新世代の通常の Store は journal を確認せず、親Aの本体を取得しないまま親Bを `register` して索引を保存できます。その索引は journal の `before` と `after` のどちらにも一致せず、次の期限切れ処理も復旧を拒否します。通常の書込みは未完了 journal がある間は拒否し、既存の中断復旧テストに別の親の書込みを挟むケースを加えてください。[Store の起動と復旧分岐](https://github.com/Motoki0705/tennis-lab/blob/95a5aa40e61a450072229b42773f521547beda92/.agents/ops/parent/state.py#L413) [journal の復旧判定](https://github.com/Motoki0705/tennis-lab/blob/95a5aa40e61a450072229b42773f521547beda92/.agents/ops/native/tl-registry/src/transaction.rs#L282)

### 無効な v2 レビュー記録が進行の重複検査から消える

実行検証で、Rust の `review_refs` が保存済みの `schema_version: 99` をエラーにせず `reviews: []` として返すことを確認しました。v2 の公開コマンドへの影響は静的な推論です。旧 Store はトランザクション開始時に全レビューの妥当性を検査します。新実装では、未取得の別の親の v2 レコードを `review_refs` が直接処理し、Python の `_validate_evidence` を通さずに未知の版を除外します。既存進行を指すその記録が除外されると、`review-request` は保存直前の重複検査でも同じPRの進行を見落とし、別の run を登録できます。v2 の照合でも未知の版や無効な実行根拠を明示的に拒否し、別の親に無効な記録があるときに進行を新規作成しないことを検証してください。[`review_refs` の抽出](https://github.com/Motoki0705/tennis-lab/blob/95a5aa40e61a450072229b42773f521547beda92/.agents/ops/native/tl-registry/src/snapshot.rs#L457) [進行の保存直前の重複検査](https://github.com/Motoki0705/tennis-lab/blob/95a5aa40e61a450072229b42773f521547beda92/.agents/ops/review/merge_gate_impl.py#L239)

### C5 統合後の読取り3コマンドで性能の受入条件を確認できない

生データの再集計による実行検証です。#2933 は `status`、`wait-worker`、`merge-status` を悪化させないことも求めています。#2969 でこの3コマンドを比較したのは C5 取込み前の `b3356377` 対 `50451374` です。C5 統合後の2回の比較は書込み3コマンドのみで、世代の起動と状態読取りが変わったマージ対象の性能を判定できません。C5 マージ `f4fe92dca` と修正後の候補を同じ `.venv`、ドライバー、c5・50 ms・warm 条件で比較し、読取り3コマンドの p95 と生データを記録してください。[#2933 の性能条件](https://github.com/Motoki0705/tennis-lab/issues/2933) [#2969 の計測記録](https://github.com/Motoki0705/tennis-lab/pull/2969)


## 担当親の方針

1. **expiry journal**
   - 置き換える前の Python の Store が、未完了の journal にどう対応していたかを確かめる。起動時に復旧していたのか、拒否していたのか。新しい経路でも、同じ契約を守る。
   - 新しい Store の書込みの transaction は、未完了の journal がある間、明示的な理由コードで拒否する。または、旧と同じ復旧を先に行う。どちらにするかは、旧の契約に合わせて決め、理由を PR 本文に書く。
   - 旧世代（Python の Store）と新世代（`tl-registry`）が並行に動く期間を前提にする。旧世代が残した journal を、新世代が壊さないようにする。
   - 既存の中断・復旧の試験に、間に別の親の書込みを挟む場合を加える。
2. **v2 のレビュー記録**
   - Rust の `review_refs` と照合の経路で、未知の `schema_version` や無効な実行根拠を、空として扱わない。明示的なエラーにする。
   - 置き換える前に Python の `_validate_evidence` が拒否していたものを、新しい経路でも同じく拒否する。漏れが無いことを、ほかの抽出経路についても確かめる（同じ種類の黙った除外が、ほかの記録の種類に無いか）。
   - 回帰試験: 別の親に無効なレビュー記録があるとき、`review-request` が新しい進行を作らずに失敗することを確かめる。
3. **読取り3コマンドの性能**
   - C5 の merge（f4fe92dca）と修正後の候補（このターンの最終 HEAD）を比べる。同じ `.venv`・ドライバーで、c5・50 ms・warm の条件にする。
   - 対象は `status`・`wait-worker`・`merge-status` の p95（CPU・壁時計）と生データである。書込み3コマンドも、最終 HEAD で同じ run に含めてよい。
   - 計測は、ほかの実行と重ならないように local job で行う。
   - 記録は、新しい記録専用 PR にする。#2969 は merge 済みである。本文は `Refs #2933, #2951` とし、[ナレッジ記録PRの作成](.agents/skills/parent-session/references/workers.md#ナレッジ記録prの作成) に従う。`## 実行証拠` の節には、JSON のコードブロックだけを置く（補足は別の節にする）。
   - 悪化があれば、原因を調べて直すか、根拠を付けて報告する。

## 進め方
- 修正ごとに回帰試験を付ける。指摘で使われた再現（所有者の不一致の v2、`schema_version: 99`）を試験にする。
- 試験と pre-commit を通して push し、PR 本文を更新する。
  - agents_ops 全体は `-n 6` 以下で実行する。
  - Rust は fmt・Clippy・test を通す。
- 一時の RUNTIME_HOME での e2e を、最終 HEAD でもう一度通す。
- 返すもの:
  - 完全な HEAD
  - 3件それぞれの対応と証拠（試験名、commit）
  - 計測の表
  - 記録 PR の番号と HEAD
  - 残る制約
- merge-continue は担当親が送る。ホストの runtime・systemd・メイン checkout は変えない。共有 `.venv` を `uv sync` しない。
