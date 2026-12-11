#4334 の採点・集計、評価仕様 v1、knowledge 記録をコミットしました。push 前の規約テストを独立ジョブで再実行中です。成功後に push し、ready PR を作成します。

- #4018 の全40ラウンド・80,752 completion を CPU で再解析し、全1,264 PPO ステップの zero-var 件数と率が学習ログに一致しました。部分報酬で揃った skip 群は Run A が694群、Run B が1,674群でした。
- Run A の旧 val N=16 は、詳細分類 pass@1 **0.566866**、pass@16 **0.765931** を再現しました。保存テキストに終了理由と token IDs がないため、打ち切り率・生成 token 長・階層報酬の zero-var は欠測として記録しました。[再解析記録](https://github.com/Motoki0705/tennis-lab/blob/81c27c1abae9eb94ab5f1deedabf6c0d1557ee7a/knowledge/nodes/event_vlm/000052-run-i4334-rl-readiness-4018-reanalysis.md)
- 対象 pytest 120件、pre-commit、採点 CLI smoke、`kg_validate.py --check-summary` に合格しました。規約テストの初回は共有 venv の SQLAlchemy 不足で収集が止まり、固定版を作業用ディレクトリに追加して再実行しています。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T090642Z_e59ca66bc8fd_i4334-prepush"]},"pr":null,"head":"81c27c1abae9eb94ab5f1deedabf6c0d1557ee7a","verification":[{"status":"passed","summary":"対象pytest 120件、pre-commit、採点CLI smoke、kg_validateに合格"},{"status":"passed","summary":"40ラウンド・1,264 PPOステップのzero-varと旧valのpass値156項目が一致"},{"status":"failed","summary":"初回のpush前規約テストは共有venvのSQLAlchemy不足で収集時に停止。固定版を作業用ディレクトリに追加し独立ジョブで再実行中"}]}