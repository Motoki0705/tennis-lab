# #3806 の調査（計画段階）: ラベルなしのイベント列の現状を測る

子 issue #3806 の「具体的な変更内容」のうち、**1. 現状の把握**だけを先に行う。実装（軌道の区間分け）は、依存する #3802（PR #3811）のマージ後に、別の指示で始める。このターンでは `src/` を変えない。

## 測ること

1. **イベント列の出どころ**: Auto のイベント列がどこで作られ、どれが Analytics の取り込みに使われているかを、コードと V6 の保存データで確かめる（`ball_events.analyze_ball_events` の規則、シーン再構成の `event_detection`、`ball_refiner_3d` のイベント推定、`point_outcome/auto_point.py`）。段ごとに、入力・出力・閾値・版を一覧にする。
2. **人手の注釈との照合（train・val）**: V6 の reviewed の接触（打球・サーブ・バウンド・ネット）を参照に、現行の Auto のイベント列の再現率・適合率・時刻の誤差（フレーム）・重複の数を、種類別に出す。対応づけの許容幅と、その根拠（フレームレートとボールの速度）を書く。
3. **誤りの分類**: 適合しないイベントと、取りこぼした接触を、原因で分ける。少なくとも次を数える: 同じ接触の二重検出、ラリー後の残球、バウンドと打球の取り違え、打った側の誤り、3D の欠測による取りこぼし、選手の近くを通過しただけのもの。分類ごとに代表のクリップとフレームを3件まで挙げる。
4. **得点の判定への影響**: マージ済みの #3798 の規則で、Auto の保留27点（train・val）のうち、イベント列の誤りが直れば決まる点はどれかを、点ごとに示す（人手のイベント列に置き換えたら決まるか、で切り分ける）。イベント列以外が原因の点は、その原因を書く。
5. **軌道の区間分けの見込み**: V6 の 3D のボール軌道で、接触のあいだが1本の飛行（重力と抗力）で説明できる割合を、人手の接触で区切った区間について測る（残差の分布、説明できない区間の数と理由）。#3811 の branch の `src/utils/physics/ball/localization.py` を読み取り専用で使ってよい。

## 返すもの

- 上の1〜5の表と、再現コマンド。出力は自分のワークツリーの `outputs/issue-3806/` に置く。
- 実装の設計案: 区間分けの方法、境目の分類に使う観測、`certain` の条件の候補、未確認区間の扱い、既存のイベント列の段のどれを置き換えるか。設計の選択肢が複数ある場合は、推奨と理由を書く。
- 受入条件（接触の種類の一致99%以上、種類別の再現率・適合率が現行を下回らない）が、測った結果から見て達成できそうか。難しい場合は、どの条件がなぜ難しいかを書く。
- test split は件数だけを数え、正誤を見ない。

## 土台（共通）

- main は `bc2e91132` 以降。事実台帳は `src/tennis_scene/analytics/facts/`、方針は `facts/policy.py`、3つの読み出しは `facts/readings.py`、監査は `facts audit`。`db_qa` は台帳の教師の読み出しから生成される（#3754、マージ済み）。
- 判定の改善のうち、マージ済みのもの:
  - #3801（PR #3809）: ペアとコート側の短い欠落をつなぐ（`identity/pairs.py`、`s3_court_pairs.v2`）。記録 `knowledge/runs/run-i3801-meiji-v6-court-pair-gaps/`。
  - #3798（PR #3815）: 得点をクリップ全体の観測から決める（`point_outcome/whole_clip.py`、`rules.py`、`evidence.py`、`flight_bounds.py`）。記録 `knowledge/runs/run-i3798-meiji-v6-whole-clip-outcomes/`。Auto は train・val の58点中31点でクリップ内の勝者が決まる（改善前30点）。
- 進行中の別の子（未マージ）:
  - #3802（PR #3811、branch `codex/parent-3714-issue-3802-primary`）: 打点と着弾点を3D軌道の当てはめで求める。共有部品 `src/utils/physics/ball/localization.py`、`s4_geometry.v5`。正式レビューの指摘の修正中。
  - #3752（PR #3799、branch `codex/parent-3714-issue-3752-primary`）: 統計の採否を台帳の読み出しに一本化。`statistics*.py`、`facts/`、Web の出典語彙を変更。マージ待ち。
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
