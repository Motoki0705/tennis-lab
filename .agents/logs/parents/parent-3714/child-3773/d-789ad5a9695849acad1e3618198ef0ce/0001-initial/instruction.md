# #3773 の実装

子 issue #3773 の本文のとおりに実装する。issue を書いた後に main が変わったので、次を踏まえる。

- **判定の規則が変わった**: 得点の判定はクリップ全体の観測から決める方式になり、保留の予測は観測の重みで順位を付け、同点では予測を出さなくなった（#3798）。打点と着弾点は当てはめた位置と誤差の幅を持つ（#3802）。ペアの区間は補完の根拠（`bridged_gaps`）を持つ（#3801）。issue 本文の「費用が同点の経路から保存順で選ばれていた」は、改善前の状態の説明である。由来の欄は、**いまの main の規則が実際に見た値**から作る。
- **件数**: 本文の「保留 3,508件」は改善前の台帳の数。いまの main での件数は測り直す。
- **親の試作**: `[local path]`（DB の行から説明を組み立てた試作。改善前の規則が前提）と、その出力 `[local path]`。どの保留に、どの観測値を見せると人間が納得できたかの参考にする。セッションの一時領域にあり、消える場合がある。本番のコードには使わず、台帳の投影の中で決定論的に作る。
- **専用 DB の中身は改善前の規則で作った行**である（読み取り専用）。いまの main の規則での台帳・監査・場面データを作るには、同じ所有者ラベル `parent-3714` で別のコンテナを自分で作り、V6 を取り込み直す。コンテナの名前とポートを報告に書く。#3808（全段の再計測）が後で同じことをするので、取り込みの手順は再利用できる形のスクリプトにして、場所を報告する。
- **変えないこと**: 保留の基準、方針の閾値、予測の選び方、統計と QA の採否。厳格統計と方針の判定が、この変更の前後で変わらないことを、同じ入力で確かめる。
- 由来を作れない保留が残る場合は、理由コード付きで件数を報告する（黙って空にしない）。
- 場面データの版を上げる場合は、旧版を読む側（親のアーティファクトの生成スクリプトは親が直す）への影響を報告に書く。

## 土台（共通）

- main は `5525f0a9d` 以降。事実台帳は `src/tennis_scene/analytics/facts/`、方針は `facts/policy.py`、3つの読み出しは `facts/readings.py`、監査は `facts audit`。`db_qa` は台帳の教師の読み出しから生成される（#3754）。統計の採否は台帳の読み出しに一本化済み（#3752、PR #3799。`analytics_statistics.v19`、`ledger_practical.v2`。方針は統計モードを持ち、標準の V6 構築は方針の指定が必須）。
- 判定の改善のうち、マージ済みのもの:
  - #3801（PR #3809）: ペアとコート側の短い欠落をつなぐ（`identity/pairs.py`、`s3_court_pairs.v2`）。記録 `knowledge/runs/run-i3801-meiji-v6-court-pair-gaps/`。
  - #3798（PR #3815）: 得点をクリップ全体の観測から決める（`point_outcome/whole_clip.py`、`rules.py`、`evidence.py`、`flight_bounds.py`）。保留の予測は観測の重みで順位を付け、同点では予測を出さない。記録 `knowledge/runs/run-i3798-meiji-v6-whole-clip-outcomes/`。
  - #3802（PR #3811）: 打点と着弾点を3D軌道の当てはめで求める（`src/utils/physics/ball/localization.py`、`s4_geometry.v5`、`contact_zone.v2`、`s4_bins.v3`。ライン判定の誤差の幅は `quality` の `line_call_error_xy_m` など）。記録 `knowledge/runs/run-i3802-meiji-v6-trajectory-localization/`。
  - #3752 の記録: `knowledge/runs/run-i3752-meiji-v6-statistics-readings/`。
- 進行中の別の子（未マージ）:
  - #3806（branch `codex/parent-3714-issue-3806-primary`）: ラベルなしのイベント列の重複の統合・種類の補正と、得点の判定のポイント外の球の扱い。`ball_events`、`ingest/auto.py`、`point_outcome/auto_point.py`・`rules.py` に触れる。
  - 同じファイルに触れる場合は、先にマージされた側を取り込んで競合を解消する。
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
