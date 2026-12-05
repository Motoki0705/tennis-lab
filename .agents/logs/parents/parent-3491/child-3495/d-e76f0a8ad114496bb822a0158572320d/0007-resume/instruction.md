# E007 再開：起点の更新と、経路がない条件の扱い

ローカルの job（`20261205T011053Z_4d4c3d75adc5_e007-feasible-scores`）は終了値0で完了しました。自動再開は、PR #3502 の HEAD が正式レビューの修正で `dd821c2f6d3adc5305755d506a86a9c465781aa5` に進んだため、`git merge-base failed` で拒否されました。

## 1. 起点の更新（親が実施済み。最初に確認してください）

親が `dd821c2f6` をこの branch にマージしました（commit `f63b13531`）。衝突は4ファイルで、両方の変更を残しています。

- `evaluate_confirmation.py`：
  - #3502 側の変更：開始エンドの判定を評価の入口（`_research_opening`）で行う。`run_evaluation` は、`head` と登録を自分で求め、引数の検証を入力の境界で行う。
  - E007 の `clip_policy` は、その上に残した。`_infer_condition` は `_research_opening` の後に `build_graph(..., clip_policy=...)` を呼び、`OnePointPerClipError` を `.infeasible` に書く。
- `confirmation/__main__.py`：`preregistration=` に加えて `clip_policy=args.clip_policy` を渡す。
- `test_baseline.py`：import の衝突だけを解いた。
- `test_evaluate_confirmation.py`：`test_evaluator_reports_every_infeasible_clip_policy_condition` を、新しい引数に合わせた（`head`・`registration` を外し、`source_commit` を monkeypatch）。

親の確認：ruff、mypy、`tests/unit/tennis_scene/analytics/point_outcome/sequence` の83件が通りました。マージの結果が意図と違えば、直してください。

## 2. 経路がない条件の扱い（親の判断）

E4 ±1（seed 42・44）と E4 ±2（全 seed）で、1クリップ1得点を満たす経路がなかった件です。

- **評価を例外で止めるのは、システムとして頑健ではありません。** 劣化した入力で制約を満たす経路がないことは、実運用でも起こります。
- 次のように変えてください。
  - 経路がないときは、その試合の全項目を保留にして、理由 `one_point_per_clip_infeasible` を明示する。黙って制約を外したり、制約なしの結果に戻したりはしない。
  - 評価では、その条件の M4 の保持を0として数え、副指標（包含・経路）は未達として数える。これで `compare` を全条件で実行できます。
- これで、E007 の採否は固定の規則で判定できます。E4 の条件が未達になるので、`adopt: false` になる見込みです。それでも、その結果をそのまま記録してください。
- E4 で経路がなくなるのは、baseline で正解の経路が分断していたのと同じ原因（接触の時刻ずれで、候補が DP に届かない）だと見ています。E003 は、この分断をなくしました。E003 の改良版（E009、worker `e003` で実行中）ができたら、E007 と組み合わせた版を親が測ります。そのため、制約の実装は E003 の変更とぶつからない形にしてください（`build_graph` の引数で切り替える今の形でよい）。

## 3. 出すもの

- 無介入の結果（M1 が両モードで +2、誤確定0）を、新しい評価コードで確認してください。DP の出力が変わらないなら、採点と比較だけをやり直せば足ります。
- 全条件の `compare` の結果、経路がなかった条件の一覧、保持と副指標。
- push して、報告して `state: "done"` で返してください。長い実行は `tl parent-local-jobs start` で独立ジョブにし、`waiting: local` で返してください。
