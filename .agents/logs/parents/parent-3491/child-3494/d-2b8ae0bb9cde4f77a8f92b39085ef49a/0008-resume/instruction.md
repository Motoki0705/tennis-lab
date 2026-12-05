# #3494 第2段階：main を取り込み、終了原因の参照 v2 を固定し、両モードの baseline を測る

第1段階と CI の修正は親が確認しました。PR #3502（HEAD `bac303900ba03de1c354427400a8c2683544514a`）の CI はすべて通っています。第2段階を始めてください。

## 前提が揃ったこと

- #3490 は PR #3512 で main にマージされました（merge `0588d9a1618c1d8ec4f6b18b4466b6bbc30d4b68`）。
  - 全試合 DP の開始の保留：`joint_evaluation._start_frame`・`sequence_store.point_columns`。
  - 全試合 DP の結果の版：`projection.RESULT_VERSION` が `match_sequence.v2` に上がった。基準推定器は `match_sequence.v1` のまま。
  - 統計入力の逐次ハッシュ、C23 ランナーの条件ごとの `release_unused_heap()`。
- 人間が、終了原因の確認画面で37点を確認しました（2026-12-05）。結果は次のファイルにあります（git 管理外のデータ）。
  - `data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/review_v2/terminal_cause_gt.review.v2.json`
  - SHA-256 `8e9fd0c67f5ce92e0a12d58b97bb4fb37a35eca5979da2099bccf78df681b06e`
  - 中の `reference_sha256` は v1（`6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02`）と一致する。
  - 中の `targets_sha256` は、親が作った対象37点の一覧（下記）と一致する。

## 1. main を取り込む

- PR ブランチに `origin/main` をマージしてください。
- 競合が出やすい場所は次のとおりです。
  - `knowledge/runs/run-i3449-sequence-error-propagation/replay_conditions.py`：#3490 は解放の呼び出しと RSS の記録を足し、#3502 は `terminal_mode="unconstrained"` の引数を1行足した。両方を残してください。
  - `sequence/` の `joint_evaluation.py`・`projection.py`、`ingest/sequence_store.py`。
- 終端モードと結果の版、取り込みのキーの関係を確かめてください。
  - 2つのモードの結果を同じ所有者で DB に保存したとき、取り込みのキーが衝突してはいけません。#3490 の正式レビューでは、同じキーで結果が違うと既存行の照合で失敗する問題が指摘されました。
  - 終端モードが `settings`（入力ダイジェストに入るもの）に含まれていれば、2つのモードは別のキーになります。含まれていなければ、含めてください。
  - 現行モードの結果が #3490 の `match_sequence.v2` と同じになるなら、現行モードの版はそのままにしてください。
  - これを PostgreSQL の統合テストで示してください。同じ入力・同じ所有者で、2つのモードの結果を保存し、それぞれの再実行が冪等であることを確かめます。
  - DB のスキーマの変更（新しい Alembic のリビジョン）が必要になったら、実装せずに止めて `needs_parent` で返してください。
- 第1段階の受入（C18 の採点の再現、モード未指定の失敗、test の拒否）を、取り込み後の HEAD で再確認してください。
  - C18 の採点の再現（得点後の単一解 5/69、勝者エンドの確定 46/69、終了原因 35/62、ゲーム終了 8/9）は、C18 の保存済みの予測に当てるものなので、変わらないはずです。

## 2. 終了原因の参照 v2 を作って固定する

C1 の参照 `terminal_cause_gt.v1.json` は変えずに、別ファイルとして作ります。

- 出力：`data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json`（v1 と同じ形式・同じ69点・同じ順序）
- 生成コードと記録：研究記録 `knowledge/research/match-sequence-confirmation/` の下に置いてください。置き場所の名前は研究記録の規約（research-session skill）に合わせてください。
  - 生成スクリプト：入力ファイル3つ（v1、確認の結果、対象の一覧）の SHA-256 を照合してから作る。違えば失敗させる。
  - 確認画面の生成コードも、記録として同じ場所に置いてください。親が作ったもので、次の2つです。
    - `[local path]`（SHA-256 `d81cc25b434b96ae83aebaf2a93283e8b2d4e3faf5aab6461f8706d8548fb2a7`）
    - `[local path]`（SHA-256 `96a1ad2d95eec1159862c1036b204d97bd9b836d42f70b28cae6960555ffdad1`）
    - 実行時の条件：C1 の生成モジュールは、`39353aec1` の `knowledge/runs/run-i2753-terminal-cause-gt` を使った。今の main では、`v4_reader` から `_validate_coverage` が消えているため動かない。このことを README に書いてください。今の main で動くように直す必要はありません。
  - 対象37点の一覧：`[local path]`（SHA-256 `cc0dd4ea44568a7e149be7de6a4b3033408b2c80c2cb33b7f86ff6676d0b1a49`）も同じ場所に置いてください。
- v2 の作り方：
  - 確認していない32点は、v1 の値をそのまま使います。`provenance` は v1 のまま（`ai_draft`）です。
  - 確認した37点は、確認の結果の `terminal_cause`・`cause_detail`・`undetermined_reason`・`deciding_contact_event_id`・`terminal_event_id` を使います。
    - v1 から1つも変わらない点は `provenance: "human_reviewed"`、変わった点は `"human_corrected"` にしてください。
    - 確認者（`reviewer_id`）と、確認の結果ファイルの SHA-256 を、点ごとか、ファイルの冒頭に残してください。
  - イベントの ID から決まる項目（`deciding_contact_side`、`terminal_frame`、`terminal_time_s` など）は、変わった ID に合わせて、V4 のイベントから計算し直してください。ID が `null` になった項目は `null` にします。勝者（`winner_side`・`winner_team`）は変えません。
  - **clip_041**：人間は終了原因をサイドアウトからダブルフォルトに直しました。サーブの記録については「2本ともフォルトにする（推奨）」を選びました。
    - `serve_attempts` を次のようにしてください。
      - e001：1本目、replay 0、`result: "fault"`
      - e011：2本目、replay 0、`result: "fault"`
      - `fault_cause` はどちらも `null`
    - e011 より後の打球は、点が終わった後のものとして扱います。
    - 勝者 A は変えません。
    - `deciding_contact_event_id` と `terminal_event_id` は、確認の結果では `null` です。C1 の検証規則がダブルフォルトに決め手の打球を求めるなら e011 にし、求めないなら `null` のままにしてください。どちらにしたかと、その理由を記録してください。
  - C1 の検証（C1 の生成コードにある参照の検証規則、終了原因の語彙、原因と勝者・打球側の整合）を、v2 の全69点に当ててください。通らない点があれば、黙って直さずに止めて `needs_parent` で返してください。
- PR 本文に、次のことを書いてください。
  - v2 の SHA-256。
  - v1 から変えた点の一覧。親の照合では、同意28点、修正9点でした。
    - 修正の内訳：v1 で unknown だった7点（clip_006・011・019・035・039・052・067）に原因が入った。clip_028 はサイドアウトからロングアウトへ、clip_041 はダブルフォルトへ変わった。
  - v1 の SHA-256 が変わっていないこと。
  - 人間の確認の出典：#3491 本文の「全体方針・合意事項」の 2026-12-05 の項。
- v2 では、終了原因が unknown の点がなくなる見込みです。M3 の分母は69になります。評価の入口が、M3 の分母と、参照の SHA-256 を出力に記録することを確かめてください。

## 3. 両モードの baseline を測る

- 取り込み後の HEAD を固定し、その commit で、両モード（現行＝終端条件なし、新版＝終端条件あり）の baseline を測ってください。
- 採点する split は train と val です。test を採点してはいけません。
  - 推定は試合全体（69点）で行い、採点だけを split ごとに分けます。
  - test の点の採点結果を、ファイルにもログにも出さないことを確かめてください。
- 出すもの（評価の入口の出力）：
  - M1〜M3
  - M4：B5 0.1%・0.25%、E4 ±1・±2フレーム、seed 42・43・44。無介入の対照で確定した勝者が、確定し続ける割合。
  - 副指標：すべての採点項目の誤確定、正解の包含（69/69）、1本の経路、1条件のピーク RSS と壁時計。
- 参照は v2 を使ってください。v1 での M3 も参考として並べてください（C18 の 35/62 との比較のため）。
- 同じ commit で2回測り、出力の SHA-256 が一致することを示してください。
- M4 では、多数の劣化条件を1プロセスで続けて再生すると、メモリが増えます。#3490 の最終計測でも、条件ごとの解放の後に、1条件あたり約6 MiB 増えていました。
  - 1条件のピーク RSS の副指標（2 GiB 以内）を正しく測るため、劣化条件ごとに子プロセスを分けるなど、条件の間で持ち越しがない形にしてください。
  - どの形にしたかを記録してください。
- 結果を、研究記録 `knowledge/research/match-sequence-confirmation/` の baseline の記録として書いてください。
  - 書くもの：実行 commit、評価コマンド、参照 v2 の SHA-256、両モード × train・val の表。
  - あわせて、新版と現行の差（終端条件の効果）と、A/B の規約の効果を、観測として書いてください。
  - これらは baseline の一部です。研究ループで「改善」として数えるのは、baseline からの上積みだけです。

## 4. 終わり方

- 関連テスト・PostgreSQL の統合テスト・pre-commit・push 前の規約テストを通して push してください。
- PR #3502 の本文を、第2段階の結果で更新してください。Acceptance checklist の各項目について、証拠を書きます。
- PR を ready にしてください。
- 完全な HEAD と検証結果を報告し、`state: "done"` で返してください。PR の CI の完了は待たなくてかまいません。

## 進め方

- 長い実行（目安1分以上の測定・pytest）は `tl parent-local-jobs start` で独立ジョブにし、`waiting: local` で返してください。報告には、投入時の出力の `job_id` をそのまま写してください。
- GPU は使いません。共有 `.venv` で `uv sync` を実行しないでください。
- PostgreSQL のテストでは、`uv.lock` で固定した版の `sqlalchemy`・`psycopg`・`alembic` を作業領域の外に展開し、`PYTHONPATH` で渡してください。
- Phase 3 の固定記録（`knowledge/runs/` の C18〜C23）の例外は、これまでどおり7箇所の「終端条件なし」の引数だけです。
- 判定の関門と系列推定の改善は、研究ループの子（#3495）で行います。このタスクでは行わないでください。
