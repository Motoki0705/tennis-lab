# PR #2767 正式レビュー major 指摘（4件すべて採用）の修正指示

正式レビュー（run `parent-2748-b4a7021f4cbe4109bfd4463d8235bea5`、HEAD `521bc7a76da04296e7a0a0ef971313a76459ddd6`）で挙がった以下4件の major 指摘を**すべて採用**します。同一ブランチ・同一 PR (#2767) に対して修正し、テスト・実データ69クリップ監査・PostgreSQL 結合テスト・pre-commit を通して push してください。

---

## 修正対象（全4件）

### 1. 既定の監査・投入で凍結 V4 ハッシュを照合し、同一ポイントの split 跨ぎを監査へ明示する
- 指摘: `clip_000` と `clip_004` の train/test 割当を交換して `SHA256SUMS` の manifest ハッシュを更新すると、既定の `analytics audit` / `ingest` が 47/11/11 のまま通ってしまう。また同一 `match_point_key` が train と test にまたがる入力でも監査に split 別件数しか出ない。S4 既定の凍結 V4 ハッシュ要求とも揃わない。
- 修正 (`v4_reader.py`, `audit.py`, `cli.py`):
  - `meiji_4cam/multiview-v4` の凍結 manifest SHA-256（`8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c` 等）を既定で照合する契約にし、明示的な別ハッシュ指定（例: `--manifest-sha256` や `--allow-unpinned` 相当の明示フラグがあるときのみ別版を許可、既定の README コマンドでは凍結 V4 ハッシュを必ず照合して改ざん/差し替えを拒否する）に固定する。
  - 監査レポート（JSON/CSV）に「同一 `match_point_key` が複数 split を跨いでいるか（`cross_split_point_keys` / `cross_split_point_count` 等）」を明示出力し、テストで split 跨ぎ検出と manifest 改ざん拒否を検証する。

### 2. サーブを含まない重複クリップの同一ポイント識別・保留明示
- 指摘: 実データの `clip_001` と、同じポイントをサーブ直後から収めた短縮クリップに同じ確認済みスコアを与えると、`_canonical_clips()` が両方を別ポイントとしてしまい、後続の連鎖検証が重複クリップをスコア不整合として拒否する。
- 修正 (`score_adapter.py`, `test_ingest.py`):
  - サーブイベントを含まない重複・部分重複クリップについても、元動画時刻（`global_start_sec`[local path]`global_end_sec` の重複・包含区間と共通イベント時刻等の根拠）または明示的な対応情報によって同一実ポイントとして正規化できるようにする。
  - 根拠が不足して同一ポイントか別ポイントかを確定できない場合は、スコア不整合で曖昧に落とすのではなく「ポイント同定が保留されたこと（理由付き）」を明示する契約にし、サーブ欠如の重複クリップおよび根拠不足保留ケースのユニットテストを追加する。

### 3. 途中開始・途中欠測のスコア連鎖を「完了試合」として報告しない
- 指摘: 実データの冒頭1点を欠測にして次点をアンカーにしても `match_complete=true` が出、最終点だけをアンカーにした確認でも接続 0 件で `status=continuous` かつ `match_complete=true` が同時に出てしまう。親 Issue の「欠けた試合を完了試合として表示しない」に反する。
- 修正 (`score_adapter.py`, `audit.py`):
  - 「採点規則上の終了スコアに到達したか（例: `reached_match_end` / `terminal_score_reached`）」と「試合開始 `(0,0)`（硬式ならセット `(0,0)` 含む）から欠測・途切れなく全ポイントが揃った完全台帳か（`ledger_complete` / `match_complete`）」を明確に分離し、途中開始・途中欠測・接続0件の最終点アンカーのみでは絶対に `match_complete=true` や完全な `continuous` にしない。
  - 冒頭欠測・途中欠測・最終点アンカーのみのユニットテストを追加する。

### 4. 手動補足内の終了原因・サーブ試行結果・確認済み勝者の矛盾を投入前に拒否する
- 指摘: レシーバー勝利の `clip_001` に、終了原因 `double_fault` と第2サーブ結果 `in` を同じ手動補足に入れると、`prepare_ingest()` が両方を `manual_confirmed` として受理し DB にも別々に挿入されてしまう。
- 修正 (`supplement.py`, `store.py`):
  - 手動補足内の `terminal_cause`・`serve_attempts`（1st/2nd/let の各結果・物理原因）・`projects.json` の確認済み `server_team` / `winner_team` の整合性を投入前バリデーションで厳密に照合し、同時に成立しない組み合わせを明示エラーで拒否する：
    - 例: `double_fault` なのに勝者がサーバー側、または第2サーブ結果が `in`、またはサーブ試行に fault が揃っていない[local path] が `in`
    - 例: 勝者がサーバー側なのにサーバー側の `double_fault` や、リターンが存在しない `ace` と矛盾する試行列 等
  - 矛盾する手動補足が投入前に確実に拒否されるユニットテストおよび PostgreSQL 結合テストを追加する。

---

## 検証・引き渡し条件
1. 共有 `.venv` 自体は変更せず、ロック固定追加依存を一時ディレクトリから参照し、専用 Compose（`POSTGRES_PORT=15458 docker compose -p tennis-analytics-2758 up -d --wait`）で PostgreSQL 結合テストと全69クリップ実データ監査（2回出力のバイト一致確認）を再実行する（完了後に Compose 停止）。
2. 新規回帰テスト・既存ユニットテスト・pre-commit（Ruff・MyPy `--follow-imports=skip`）をすべて通す。
3. 同一ブランチ `codex/parent-2748-issue-2758-primary` に commit・push し、PR #2767 本文の HEAD・検証結果を更新した上で、新 HEAD SHA と各指摘（1〜4）の対処・検証結果を報告して、PR CI 完了前に `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}` を返す。
