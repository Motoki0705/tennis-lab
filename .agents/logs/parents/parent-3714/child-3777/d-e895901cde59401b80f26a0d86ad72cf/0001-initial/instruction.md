# 委任: 子 #3777 サーブのやり直しの区間を理由にした保留を緩めたときの効果を測る（調査）

親 #3714 の本文と子 #3777 の本文を先に読む。#3777 の Acceptance checklist が受入条件。この委任は調査で、本番の規則・統計・台帳を変える PR は出さない。計測のコードと結果は `outputs/issue-3777/` に置き、最終報告で場所と SHA-256 を返す。knowledge の記録は、親が人間の判断を受けてから別に依頼する。

## 土台（共通）

- main は `d547c289eb7d9a5cf352f29532e0629f86fdfacc`（PR #3749 のマージ）以降。台帳は `src/tennis_scene/analytics/facts/`。方針は `facts/policy.py`、3つの読み出しは `facts/readings.py`、追加の予測は `facts/saved_predictions.py`、監査は `facts audit`。
- 明治 V6 の固定出力（読み取り専用の入力）: `[local path]` に、2構成の `*-policy.json`、`*-facts.json`、`*-strict.json`、`*-teacher.json`、`*-practical.json`、`*-comparison.json`、`*-statistics.json`、`*-scenes.json` がある。方針の SHA-256 の先頭は reviewed_sequence `23e9979941f0a732`、Auto `3cfbc5acc059dddf`。
- 既定の閾値（90%・70%・10件）での方針: reviewed_sequence は `relax` なし、`reject` は勝者・勝者ペア・得点前後スコアの `multiple_candidates`（`match_sequence`）、`estimate` は着弾・サーブ結果・勝者ペアの4群。Auto は `relax` が `contact_kind`・`contact_probable`（`rule`、350/354）、`reject` が勝者とスコアの3群。A/B の割当の予測は参照と同一出典と分かり、保留のまま。閾値は人間の確認待ちで、方針ファイルは差し替えうる。方針を引数またはファイルで受け、コードに判定を埋め込まない。
- knowledge の記録: `knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/`（監査）、`knowledge/runs/run-i3737-meiji-v6-fact-hold-policy/`（方針。PR #3750 がマージ進行中で、未マージなら branch `codex/parent-3714-issue-3737-knowledge` を読む）。新しい run はこれらを親にする。
- 専用 DB（所有者ラベル `parent-3714`。行を変えない。書き込みが要る検証は自分で別のコンテナを同じラベルで作る）:
  - `tennis-lab-3714-v6`（`127.0.0.1:55616`）: reviewed_sequence。`owner_team_id=1`、`ingest_run_id=1`、`match_context_id=1`。
  - `tennis-lab-3714-audit-v6`（`127.0.0.1:55618/tennis_analytics`）: Auto は `match_context_id=1`、GT 参照は `2`。
- 本番 DB（`tennis-web-production-db`）と他の担当の `tennis-web-*` コンテナには触れない。
- 統計の経路選択と紐付けは共有関数（`point_outcome/sequence/selection.py`、`sequence_outcomes.py`）を使う。同じ判定の別実装を作らない。静かなフォールバックを作らない。

## 進め方（共通）

- ブランチとワークツリーは親 CLI が用意したものを使う。PR は main を base にし、本文に `Closes #<子issue>` を書く。knowledge の記録は別の記録専用 PR（`Refs #<子issue>, #<実装PR>`）にする。
- PR CI は使わない。対象テスト、影響範囲の回帰、push 前の規約検査、Ruff、mypy を通してから push する。
- test split の正誤は採点しない。
- 受入条件・範囲の変更が要ると判断したら、`needs_parent` で観測結果と必要な判断を返す。

## この子の指定

- 親が確かめたこと（clip_029、reviewed_sequence の `match_sequence_points` 30行目）:
  - 注釈のイベントは、1本目のサーブ（フレーム145）、ネットフォールト（166）、ポイント外のバウンド5個（188〜268）、2本目のサーブ（435）、以降のラリー（948まで）がすべて `certain` で付いている。ボールの3D位置は全フレームにある。
  - クリップの `metadata_json.unlabelable_intervals` に、フレーム263〜434（1本目のフォールト後の残球を分離できない）と958〜989がある。規則の「実測」は `ball_3d_valid & ball_event_coverage`（`point_outcome/flight_bounds.py` の `measured_frames`）なので、263〜434は未確認になる。
  - `point_outcome/rules.py` の `_serve_restart_problem` が `evidence.covers(first, last)` を満たさず `serve_restart_tracking_gap` を返し、呼び出し側が `hold(...)` で即座に終える。2本目のサーブは `serve_result_unobserved` のまま残る。
  - 同じ理由の点は reviewed_sequence で7点（clip_016・023・028・029・048・049・055。split は train 3・val 2・test 2）。7点とも1本目がフォールト（ロング4・ネット3）。
- 緩める条件の案は、少なくとも次を比べる: (a) 前の試行がフォールトで確定し、あいだの未確認の区間に含まれる観測がポイント外だけのとき、未確認を理由に止めない。(b) (a) に加えて、次のサーブが同じ側・同じ選手であることを求める。ほかに妥当な案があれば足す。レット後のやり直しにも同じ問題があるかを確かめる。
- Auto では、未確認の区間は注釈ではなくボールの3D位置の欠測と検出の範囲から来る。同じ案を当てたときの差を分けて出す。
- 計測は本番の経路を変えずに行う。規則の関数に引数を足す場合は、既定の出力がバイト一致することをテストで示す。専用 DB は読むだけ。書き込みが要るなら、同じ所有者ラベルで別のコンテナを作る。
- 最終報告に書くもの: 点の一覧、案ごとの「新しく決まった点・正解・誤り・既存の確定が変わった点」（train・val、test は件数だけ）、厳格統計で変わるセルの数と例、QA の設問数の変化、誤りの点の場面、推奨する案とその理由、未確認の事項。
