# 子 #3802 への追加の文脈

子 issue の本文と、下の共通の文脈に従って進める。進め方は任せる。

## この子に固有の補足

- 最初に、`src/utils/physics/ball/`（`fitting.py`・`dynamics.py`・`record.py`）と `src/tasks/ball_refiner_3d` が何を提供しているかを確かめ、イベントの前後の飛行の当てはめに使える部品を選ぶ。ソフトテニスのボールは軽く、抗力が大きい（親の概算で、20 m/s のとき減速が 10 m/s² を超える）。重力だけの放物線では、数フレームを超える当てはめで位置がずれる。
- 親の粗い試作（`fit.py`）では、前後それぞれ6フレームの2次式から求めた接地点の食い違いの中央値が 0.07 m、90パーセンタイルが 0.26 m だった。当てはめの質が悪い例を含む数字なので、目安にとどめる。3D の誤差（校正、三角測量）も含めて、確定に使う余白の下限を実測から決める。
- イン・アウトが分かっている着弾の作り方（親の集計）: サーブはサーブの GT（`point_outcome_gt_serve_attempts` の `in`[local path]`fault`）、最後の打球は終了原因 GT v2（`out_*` はアウト、`unreturned` はイン）、ラリー中の着弾は「相手が返球してラリーが続いた」ものをイン。参照と出典を共有するものは、同一出典として分けて数える（`facts/references.py` の考え方に合わせる）。
- 3Dの誤差より線に近い着弾は保留でよい。train の clip_008（最後のボレー。余白 0.01〜−0.14 m）、clip_033（0.07〜0.09 m）、clip_041（2本目のサーブ。0.10〜0.21 m で参照はフォールト）は、位置だけでは決めない例。
- 打点ゾーンの境界（サービスライン ±1 m、ベースライン ±1 m）の定義は変えない。変えるのは、位置の求め方と、保留にする条件。
- 得点の判定（`point_outcome/`）は、別の子（#3798）が同時に作り直している。この子は `point_outcome/` の規則を変えない。得点の判定が当てはめた着弾点を読むための接続は、後続の子で行う。そのために、当てはめた位置と誤差を、幾何の出力（`ShotGeometry`、`quality_json`）から読める形にしておく。
- 幾何の再生成は CPU で足りる見込み。長時間の再実行は `tl parent-local-jobs` を使う。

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
