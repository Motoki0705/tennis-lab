# #3276 実装指示（C14: multiview-v6 で既存の統計を再抽出し、V5 との差を比べる）

子 Issue #3276 の本文（`gh issue view 3276`）の目的・範囲・受入条件を満たしてください。

## 背景
- multiview-v6 は #2882 で公開・検証済みです（公開 commit は main の `455ef5c08`）。構成は T2 追跡＋S1（`max_nfev` 800）＋B0 です。ボール配列とイベント注釈は V5 とバイト一致です。
- V6 の公開者による品質の要約（v5→v6、69クリップ）:
  - 4人実測 94.59%→99.24%
  - 4人配置済みメッシュ 90.74%→97.33%
  - メッシュ欠落 2.45%→0.73%
- GT の選手リンクの状態は、accepted 271・mixed_track 2・unresolved 3 です。自動連結 `match_default` は、確定 GT の271トラックすべてに一致しています。

## 進め方
1. まず、V6 を analytics の既存の入口（ingest・hitter・geometry・identity・metrics）で読めるかを確かめます。読めない箇所は、Issue の方針どおり最小の変更で明示的に受け付けます。
2. C5（`knowledge/runs/run-i2939-meiji-analytics-comparison`）と C8（`knowledge/runs/run-i3002-meiji-gt-demo-db`）の記録にある手順・設定を再利用します。V5 の数値はそれらの記録から取り、必要なら同じ手順で V5 を再生成して照合します。
3. C8 の V6 世代のダンプは、C8 と同じ非公開の Hugging Face データセットに、新しいフォルダとして置きます。既存のフォルダは変えず、公開範囲も変えません。
4. V5→V6 の差の原因を確かめる事例は、ID の出典・身体配置・追跡のどれが効いたかが分かるものを選びます。

## 共通の約束
- 共有の `.venv` で `uv sync` を実行しない（GPU のパッケージが消える）。analytics の PostgreSQL のテストでは、`uv.lock` で固定した版の `sqlalchemy`・`psycopg`・`alembic` を展開済みの `.claude/worktrees/parent-2748-issue-2914-primary/outputs/analytics-test-deps` を `PYTHONPATH` で渡す。
- 静かなフォールバックを作らない。互換のための shim や別名を残さない。`*_cache_compatibility.json` は変えない。
- 対象データは meiji_4cam だけ。V6 の公開物（`data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6` と `multiview-v6-identity`）と、V4・V5 の公開物は変えない。
- PR の本文と Issue のコメントは日本語で書く。ローカルの絶対パス、セッション ID、メールアドレスを公開の文章に書かない。
- 長い実行（push 前の規約テストを含む）は、ローカルジョブとして起動し、job ID を `kind: "local"` で宣言してターンを終える。
- 判断が必要なこと、受入条件を変える必要があることは、実装せずに `needs_parent` で返す。
- 報告には、受入条件ごとの結果と証拠、完全な HEAD、PR の URL を書く。PR の CI の完了は待たずに `state: "done"` を返す。
