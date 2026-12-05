#3579 は項目9の範囲判断が必要です。項目11・13・8の削除は、`codex/parent-3524-issue-3579-primary` の `07e6301d2f80acbe96d93e3d513ae9f9cce2eecf` にコミットしました。対象は Clip Studio の v1 台帳、v2 ボール注釈の取込とベンチ3本、gallery の旧人物成果物表示です。

固定 Meiji V6 の69クリップすべてで、SceneResult v2・v4 の保存済み descriptor が `gvhmr_aligned_*` の4欄を持っていました。`clip_000` の実データで、4欄を型から除くと型付き読込が失敗することを再現しました。項目9は保留しています。保存済み descriptor の復元対応を項目9に含めるか、先に3項目をPRにするか判断をお願いします。

対象回帰428件、analytics 727件（PostgreSQL 結合69件を含む）、knowledge の再現パス検査、pre-commit が通りました。固定台帳69クリップと、`clip_000` の固定観測・v5 archive 各356フレームも読み込めました。prepush は `20261205T103534Z_f3b57b6a7bf1_issue-3579-prepush` で実行中です。PRは範囲判断待ちです。 [#3579 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3579#issuecomment-7436592279)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}