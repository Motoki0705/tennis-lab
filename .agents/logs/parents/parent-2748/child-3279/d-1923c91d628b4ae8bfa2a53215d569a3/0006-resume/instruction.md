# #3279 再開指示（#3310 のマージ後の統合）

PR #3310（#3282、C16）が main にマージされました（merge commit `93c9275133a24a04d726ce3734bb67a18e6ea116`）。

PR #3313 の major 3件の修正は、親が照合を終えました。
- 親が実行した関連テスト（point_outcome 全体と統合テスト）142件が通過しました。
- 85/94件になった理由（`clip_026` の点候補の統合）の記録も確認しました。

前回の指示の4節に従って、main を取り込み、#3310 と統合してください。

## やること
1. 最新の main を取り込み、`identity/pairs.py` と `src/utils/configuration/inventory.py` の競合を解消する。
2. ID の P 軸照合と区間変換を、#3310 の `sidecar_identity_spans` と、この PR の `auto_link_spans` の間で共通化する。
   - 共通化は、重複した照合と変換を1か所にまとめる範囲にとどめる。
   - 既存の Auto の入力制限（`source=auto_link`、status は accepted・unresolved だけ、frame_intervals なし）と、出力の証拠（`sidecar_row` など）を変えない。
   - #3310 の `sidecar_identity_spans` の挙動（`validate_player_identity_rows` による検証、`frame_intervals` 対応）も変えない。
3. inventory には、両方の CLI の登録を残す。
4. この PR の knowledge ノードを、main の次の連番へ振り直す。#3310 が179を使った。`.sequence` とノードのファイル名・リンクを揃える。
5. 統合のあとで、次を確かめる。
   - **既存の Auto 統計:** C4 の Auto スコア台帳と、Auto の `player_id` の区間。統合前とバイト一致すること。
   - **#3310 の出力:** 両 ID 条件の候補 JSON と監査 JSON を、`knowledge/runs/run-meiji-v6-player-observations/repro.sh` の固定ハッシュと照合する。
   - **この PR のベースライン:** 3条件で、計時を除いて保存出力と一致すること。
   - **テスト:** 関連テストと、push 前の規約テスト。
   - 長い実行はローカルジョブにして、`kind: "local"` で返す。

## 報告
- 統合の commit、共通化した関数の名前と呼び出し元を書く。
- 上の照合結果（ハッシュ一致の有無）を書く。
- 新しい knowledge の連番と、完全な HEAD を書く。
- 同じ PR に push し、PR 本文の統合の節を更新する。
- 共通化で既存の挙動を変える必要が出たら、実装せずに `needs_parent` で返す。
