# #3202 第3段階: Herdrの担当表示とhookの通知を複数担当に対応させる

担当Issue #3202 の本文（具体的な変更内容・対象外・Acceptance checklist）を実装範囲とする。設計の根拠は、親 #3101 の「全体方針・合意事項」と[調査結果](https://github.com/Motoki0705/tennis-lab/issues/3177#issuecomment-7321435650)の該当節（1. 前提箇所、5. 分割と反映順）。調査は main `409c6bebc07b` 時点のものなので、現在の main で行番号と挙動を確かめ直す。

前の段階で入ったものを使い、同じ判定を作り直さない。

- 第1段階（#3199、PR #3205）: セッション単位の記録・要約・担当一覧（`parent/session_records.py`、`parent/assignments.py`）、役割の判定、`assignment_binding`。
- 第2段階（#3200、PR #3212）: 掲示板の名前・受信箱・配送経路のセッション単位化（v7/v8）、`board/membership.py`、`board/retirement.py`、経路の再検証。

## 守ること

- **2件目の担当の解禁はしない（第5段階）。本番の共有stateは移行しない（第4段階）。** 複数担当の挙動は、registry・掲示板のstateを直接組み立てたfixtureで確かめる。現行の単一担当の表示・通知は、従来どおり動くこと。
- **静かなフォールバックを作らない。** 担当集合・要約・通知の対象の親を照合できないときは、推測で最初の親を選ばない。理由を付けて明示的に扱う（表示の保留や配送の停止など）。
- **旧世代との互換を設計に含める。** 前の2段階の正式レビューでは、毎回この種の問題が見つかった。
  - Herdrのトークン名（`tl_name`・`tl_parent`・`tl_issue`・`tl_topic`・`tl_owner`・`tl_worker_result_label`）は互換期間中に変えない。起動済みのagyラッパーやhookは、旧世代のコードで表示を読み書き・消去する。新しい値の形（担当キーの集合、複数の番号）を旧世代のコードが読んでも壊れないか、壊れるならどう防ぐかを確かめ、テストする。
  - `ci_watch` の送信キーとCodexの照合マーカーを変えても、既存の配送受領・再試行キーで、旧形式の未配送分を二重に送ったり失ったりしないこと。
  - review progressionの通知は、固定世代のcontrollerが送る。新しい世代のhookがそれを正しく受け取り、照合できること。
- **公開出力に私的な値を出さない。** セッションID・`session_key`・ローカルパス・private stateの場所を、Herdrの表示、hookの通知文、CLIの出力、エラー文に出さない。
- worktreeの期限処理は、規則（使用中でも免除しない、336時間で強制削除）を変えない。複数担当のセッションでは全担当を解除し、解除した親を全件、出力に報告する。
- 各README（herdr_labels・board・review・ci_watch・worktree_cleanup）と `.agents/skills/parent-session/references/display.md` を正本として更新する。同じことを2か所に書かない。

## 引き渡し

必要なローカル検証とpre-commitを通してcommitし、`scripts.ci_metrics.prepush` を実行してからpushする。`Closes #3202` を書いたready PRを日本語で作成する。Acceptance checklistの各項目について、証拠（テスト名と実行結果）を本文に載せる。旧世代との互換の確認結果も本文に書く。PR番号・完全なHEAD・規約テストを含む検証結果を報告し、PR CIの完了前に `state: "done"` を返す。

設計上の判断で、合意（#3101 の全体方針）や #3202 の範囲を変える必要が出たら、独立した部分の実装は止めずに進め、理由と選択肢を付けて `needs_parent` で返す。
