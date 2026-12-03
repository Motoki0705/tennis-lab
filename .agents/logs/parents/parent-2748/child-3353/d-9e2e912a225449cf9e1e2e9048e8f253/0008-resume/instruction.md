# #3353 親からの修正指示（正式レビューの前）

結果と事前基準に沿った「採用見送り」の判断は確認しました。採用の扱いは、親が人間と確認します。この PR で採用基準や結論を変えないでください。

## 修正：テストが実行順に依存して失敗する
- **再現**：`test_baseline.py::test_joint_reference_changes_only_scoring_and_development_omits_test` は、新しいプロセスで単独に実行すると失敗します。

  ```
  pytest -n 0 "tests/unit/tennis_scene/analytics/point_outcome/sequence/test_baseline.py::test_joint_reference_changes_only_scoring_and_development_omits_test"
  ```

- **原因**：推論中の `open` をすべて禁止しています。そのため、`analyze_ball_events` が遅延 import する `src.utils.rendering` → matplotlib の `matplotlibrc` 読み込みで `AssertionError: Inference unexpectedly opened a file` になります。先に matplotlib を import したテストがあると通るので、`-n auto` の割り振り次第で CI が落ちます。
- **直し方**：
  - 推論中に開いてはならないファイル（参照・採点のファイル）だけを対象にし、それらが推論の後にだけ開かれることを確かめる形にしてください（C15 の `test_v6_cli_keeps_reference_and_human_identity_files_out_of_inference` と同じ考え方）。
  - 遅延 import を先に済ませて回避する方法は、ガードの意味が実行環境に依存するので避けてください。
  - 同じパターンのテストがほかにもあれば、同様に直してください。
- **確認**：
  - 上の単独実行と、`-n auto` での関連テスト全体の両方で通ることを確かめてください。
  - 推論の途中で参照ファイルを開くようにわざと変えると、このテストが失敗することも確かめてください。

## knowledge の連番
- この PR は 183 番のままにしてください。並行する C17（PR #3371）も 183 を使っていますが、親が C17 の側を 184 に振り直します。
- push の前に最新の main を取り込み、`kg_validate.py --check-summary --base-ref origin/main` を確かめてください。

報告には、修正の内容、2通りのテスト結果、完全な HEAD を書いてください。
