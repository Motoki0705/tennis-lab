# #2914 最終統合と最終監査の指示（PR #2919・#2921）

S3（#2913）の PR #2917 が main にマージされた（merge commit `52da87336871598dea4e8f979941a85ed1974975`）。記録 PR #2918 もマージ済み。この後の作業を終えたら、親が #2919 の正式レビューを依頼する。

## 1. main の取り込み
- `git fetch origin` して `origin/main` を #2919 のブランチに取り込む。#2917 の Round 1 修正で S3 は次のように変わった。取り込んだ後の S3 の実装で集計が正しく動くことを確認する。
  - 別クリップのサーブ試行を元映像時刻で統合する（`identity/serve_merge.py`）。
  - 試行間に未分類の接触があれば番号を保留する。
  - 観測マスクと元映像時刻を照合する。
  - 点文脈のサーブだけを A/B アンカーにする。
  - SceneResult v5 リリース自身の manifest で S1・S2 を行える。
- `shot_attributions` の列名・意味は変わっていない。打球帰属は引き続き S3 の行だけを読む。

## 2. S4 の幾何を再構築リリースで行えるようにする（v6 への差し替えに必要）
- #2917 の作業者の調査では、S1 の `audit`・取込みと S2 の `hitter` は、リリース自身の manifest（`scene_schema_version=5` の ingest run）で動く。S4 の `geometry` は V4 限定の検査で止まる。
- #2914 の範囲（multiview-v6 へ同じ経路で入力を差し替えられること）として、S4 の `geometry` と保存時の系譜検査を、SceneResult v5 リリースの ingest run でも動くようにする。方式は #2917 の `db/hitters.py`（ingest run の版で分岐し、`IdentityBenchmark` で照合し、リリースのコンポーネントの SHA-256 を記録する）に揃える。V4 の幾何で代用する経路は作らない。
- 選手配列・ボール軌道・イベントコンポーネントが V4 と異なる fixture で、公開コマンドを通して「取込み → hitter → geometry → identity → attributions → metrics generate → metrics evidence」が通る PostgreSQL 結合テストを作る。V4 系譜の行が混ざった入力は拒否されるか、理由付きで欠落する。

## 3. multiview-v5 全 69 clip の最終監査
- 取り込んだ後の main と本ブランチで、README の手順どおりに公開コマンドで、取込み・hitter・geometry・identity・attributions・`metrics generate`・`metrics evidence` を通す。
- 個人・ペア・サーブ試行を使う指標も含め、すべての metric について次を報告する。
  - 列ごとの抽出可能率・計数・保留と除外の理由
  - 2回の再生成で、計数・対象 ID・除外理由・スナップショット ID が一致すること
  - 個人・ペア・チームの各セルから元フレームへ遡れること
- サーブ番号の大半が保留（94試行のうち番号確定は7件程度）である影響を、`first_in` などのサーブ系指標の status（partial/unavailable）と分母に明示する。
- 記録 PR #2921 を最終結果に更新する。PR #2918 がマージされて `knowledge/nodes/tennis_scene/000119-*` と `.sequence` を使ったので、#2921 のノードは main の `.sequence` に続く番号へ付け替える。`kg_validate.py --check-summary --base-ref origin/main` と `kg_repro_paths.py` を通し、本文の実行証拠（HEAD・コマンド・結果）を更新する。

## 検証と報告
- 最終 HEAD で、analytics の単体テスト、PostgreSQL 結合テスト、`db check`、変更した Python の pre-commit（Ruff・mypy）を実行する。共有 `.venv` で `uv sync` を実行しない。1分以上かかる処理は `parent.local_jobs` で起動する。
- PR #2919 の本文を最終 HEAD に合わせて更新する。受入条件ごとの確認、S4 の変更と方式、69 clip の最終数値、キャッシュ identity の digest の変化、未確認事項（multiview-v6 の実データ）を書く。
- 報告には、最終 HEAD（#2919・#2921）、検証結果（件数・所要時間）、監査の主要な数値、S3 を取り込んで変わった数値を書く。PR CI の完了前に `state: "done"` を返す。
