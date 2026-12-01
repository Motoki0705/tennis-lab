# PR #3052 の正式レビュー（round 1）: major 1件の修正

指摘（採用する）:
- `.agents/ops/shared_memory/schema.py:150` の `jst_today` は、タイムゾーンを確認せず `astimezone()` を呼ぶ。naiveな日時はホストのローカル時刻として解釈される。
- 例: `.agents/ops/shared_memory/autodream.py:370` の `clock` に `datetime(2026, 11, 29, 15, 0)` を渡すと、基準日が `TZ=UTC` では11月30日、`TZ=Asia/Tokyo` では11月29日になる。

修正内容:
- `jst_today` は、`utcoffset()` が `None` の入力を明示的に拒否する（理由つきの例外）。
- AutoDreamでは、注入した時刻を変換する前に同じ検査を通す。ほかに外から時刻を受け取る呼出側があれば、同じく検査する。
- 回帰テストを追加する。naiveな時刻を拒否すること、`TZ` を変えても基準日が変わらないこと（例: `TZ=UTC` と `TZ=Asia/Tokyo` の両方で同じ結果）を確かめる。

同じPR・同じbranchへpushし、新しい完全HEADと検証結果を報告して `done` を返す。
