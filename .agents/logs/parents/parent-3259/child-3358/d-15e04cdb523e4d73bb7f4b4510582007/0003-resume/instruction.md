# 親の判断: architecture-boundaries のレーン変更を元に戻す（PR #3363、同じbranch・同じPRへpush）

修正 fae6c08 のうち、`scripts/ci_metrics/lanes.json` の `architecture-boundaries`（`tests/e2e/development/test_architecture_boundaries.py`）に依存パスを登録して通常PRのCIで要求するようにした変更は、人間の判断と矛盾するので元に戻す。

- 根拠: #1544 の2026-10-30の人間の判断「③ 設計全体の走査：`test_architecture_boundaries.py`、170秒。PRでは実行せず、main の全件 run で検出する。」（https://github.com/Motoki0705/tennis-lab/issues/1544 のコメント「外す範囲の決定」）。`paths: []` と元の reason（#1544）はこの判断の記録である。
- 正式レビューの指摘1のうち architecture 検査の漏れは、この判断で受け入れ済みの「main の全件 run での検出」に当たる。親が merge-continue で対象外の理由として記録する。このPRでは変えない。

## やること
1. `lanes.json` の `architecture-boundaries` を base（`paths: []`、元の reason）に戻す。
2. それに伴う README（ja・en・zh-CN）の architecture-boundaries の記述と、`test_lanes.py` の `test_script_consumer_cannot_defer_the_removed_tennis_scene_import_check` 等、この変更のためのテストを戻すか調整する。architecture 検査が通常PRでは繰り延べられ、mainの全件runで実行されるという既存の契約を、テストが引き続き確かめるようにする。
3. ほかのレーンへの依存パスの追加（エージェント文書、ラベル設定・テンプレート、ライセンスリンクのMarkdown）と、終了値75の修正は残す。これらは #1544 の「関係するパスを変えたPRでは実行」に沿う。
4. PR本文の「レビュー指摘への対応」の指摘1を更新する。architecture 検査は #1544 の人間の判断で PR から外し、main の全件 run で検出すると明記する。ほかのレーンの漏れは修正済み、廃止スキル名の横断検査の漏れは残件として記録したことを書く。
5. 変更箇所の回帰テストと規約テストを通してからpushする。

最終報告: 新しい完全なHEAD、戻した範囲、検証結果。
