[PR #2767](https://github.com/Motoki0705/tennis-lab/pull/2767) にレビュー4件の修正を push し、本文の検証証拠を更新しました。HEAD は `a165cc86b2faa088c0c14c69a7cddb5203a58c2f` です。

1. `audit` と `ingest` は既定で凍結 V4 の manifest と SHA256SUMS を照合します。実データのコピーで train/test を入れ替え、SHA256SUMS を更新しても両コマンドが拒否することを確認しました。監査には同一点の split 跨ぎを出力します。
2. 実データ `clip_001` のサーブ後から始まる短縮コピーを、共通イベントの元時刻で同一点に結び付けました。共通根拠が不足する場合は、クリップ単位の確定スコアと同定保留の理由を保存します。
3. 終了スコアへの到達と試合台帳の完了を独立に判定します。冒頭欠測・途中欠測・最終点アンカーのみのケースで、終了スコアに達しても台帳が未完了になることを確認しました。
4. 手動の終了原因・サーブ試行・確定勝者を照合します。`double_fault` と第2サーブ `in` の組み合わせは、PostgreSQL に行を追加する前に拒否されました。

全69クリップで SHA-256 照合829件、最大時刻誤差0秒、スコア連鎖68接続、採用620件・除外293件を確認しました。split 跨ぎと同定保留は各0件です。[JSON 監査]([local path])、[CSV 監査]([local path])、DB エクスポートはそれぞれ2回の出力がバイト一致しました。投入定義は `2` とし、旧定義 `1` のエクスポートも従来の出力と一致しました。

単体テスト211件、PostgreSQL 結合テスト12件、pre-commit の Ruff・MyPy が通過しました。専用 Compose は停止済みで、[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46178436087) は実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}