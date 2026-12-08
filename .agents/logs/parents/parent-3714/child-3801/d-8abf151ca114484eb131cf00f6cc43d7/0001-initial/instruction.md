# 子 #3801 への追加の文脈

子 issue の本文と、下の共通の文脈に従って進める。進め方は任せる。

## この子に固有の補足

- 親の集計（reviewed_sequence の `team_pair_assignments` 421区間）: コート側が決まった区間は256件で合計91,136フレーム、決まらない区間は165件で中央値4フレーム、合計953フレーム。保留理由は `court_roster_incomplete` 130件、`court_roster_not_stable` 35件。Auto も同じ区間（同じ再構成を使うため）。
- 最初に、保留165区間を「前後が同じ組み合わせ」「前後が違う」「クリップの端」「片側しかない」に分け、長さの分布を出す。つなぐ対象と上限は、その結果から決める。
- 不感帯（ネットから 0.35 m）と最短の安定時間（0.25 秒）は、区間の始まりを決める条件として残してよい。変えるのは、一度安定した後の短い欠落の扱い。
- #3752 が `scoring_team` の台帳への投影（A/B の区間）を変えている。先にマージされた側を取り込む。

## 土台（共通）

- main は `d65c4b697` 以降。事実台帳は `src/tennis_scene/analytics/facts/`、方針は `facts/policy.py`、3つの読み出しは `facts/readings.py`、監査は `facts audit`。`db_qa` は台帳の教師の読み出しから生成される（#3754、マージ済み）。
- 進行中の別の子: #3752（統計の採否を台帳の読み出しに一本化。branch `codex/parent-3714-issue-3752-primary`。`statistics*.py`、`facts/`、Web の出典語彙を変更中）。同じファイルに触れる場合は、先にマージされた側を取り込んで競合を解消する。
- 改善前の明治 V6 の固定出力（読み取り専用の比較基準）:
  - 監査と場面: `[local path]`（`reviewed_sequence-*.json`、`auto-*.json`）。
  - 方針と読み出し: `[local path]`。
  - サーブのやり直しの計測: `[local path]`（`report.md`、`contact-window/report.md`）。
  - knowledge: `knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/`、`run-i3737-meiji-v6-fact-hold-policy/`、`run-i3754-meiji-v6-ledger-qa/`。新しい run はこれらを親にする。
- 専用 DB（所有者ラベル `parent-3714`。**行を変えない**。書き込みが要る検証は、同じラベルで別のコンテナを自分で作り、終わったら報告に名前を書く）:
  - `tennis-lab-3714-v6`（`127.0.0.1:55616`、DB `tennis_web_dev`、ユーザー `tennis_web_builder`）: reviewed_sequence。`owner_team_id=1`、`ingest_run_id=1`、`match_context_id=1`。
  - `tennis-lab-3714-audit-v6`（`127.0.0.1:55618/tennis_analytics`）: Auto は `match_context_id=1`、GT 参照は `2`。
- 本番 DB（`tennis-web-production-db`）と他の担当の `tennis-web-*` コンテナには触れない。
- 親の調査の全文: https://github.com/Motoki0705/tennis-lab/issues/3714#issuecomment-7486877474
- 親の試作（読み取り専用の参考。セッションの一時領域にあり、消える場合がある。本番のコードには使わない）: `[local path]`
  - `proto.py`: イベント列と保存済みの着弾判定だけで、最後のサーブから始まるラリーの終端から勝者を決める試作。train・val 58点で43点を決め、42点が一致（現行と併せて46点、誤り1＝clip_041）。
  - `points_r2.py`・`points_a.py`: 保留の点のイベント列と参照の一覧（reviewed、Auto）。
  - `fit.py`・`fit_eval.py`: 着弾の前後を2次式で当てはめて接地点を求める粗い試作と、イン・アウトが分かっている173件の着弾での余白の比較。根が見つからない場合が多く、精度の確認には使えない。考え方の参考。
  - `zone.py`: 打点ゾーンの保留と境界からの距離。
  - 入力の DB の表は `[local path]` に書き出してある。

## 進め方（共通）

- ブランチとワークツリーは親 CLI が用意したものを使う。PR は main を base にし、本文に `Closes #<子issue>` を書く。PR 本文は日本語。knowledge の記録は別の記録専用 PR（`Refs #<子issue>, #<実装PR>`）にする。
- PR CI は使わない。対象テスト、影響範囲の回帰、push 前の規約検査、Ruff、mypy を通してから push する。
- **誤りを増やさないことを優先する**。新しく確定した事実は、独立な参照がある限り train・val で全件照合する。不一致は保留に戻すか、参照側の誤りの根拠を示して親に返す。
- 規則の条件や閾値は train で決め、val で確かめる。**test split の正誤は見ない**（件数だけ）。1試合69点しかないので、個別の点に合わせた条件を足さない。条件は、物理かルールで説明できるものに限る。
- 静かなフォールバックを作らない。決められない場合は、理由を持つ保留にする。
- 意味のあるテストを設計してから書く（`tests/README.md`）。`src/utils` に置く部品は必須。
- 受入条件・範囲の変更が要ると判断したら、`needs_parent` で観測結果と必要な判断を返す。
