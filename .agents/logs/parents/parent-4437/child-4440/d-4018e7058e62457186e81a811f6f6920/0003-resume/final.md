#4440 の4つの学習経路を削除し、[PR #4475](https://github.com/Motoki0705/tennis-lab/pull/4475) をreadyで作成しました。長系列で使っていないモデルと設定は維持し、使用実績をknowledgeのrunとともにPRへ記録しました。

対象HEADでruff・mypyと規約テスト373件が通過しました。長系列DPT・query、ConvNeXt heatmapのHydra合成は削除前と一致し、公開CLIでCPU各1更新を確認しました。注釈のunit・E2Eも283件通過しています。共有DATA rootで失敗した出力パスのテストは、同じHEADの独立環境で110件すべて通過しました。

全体の合否は[手動CI](https://github.com/Motoki0705/tennis-lab/actions/runs/48972270673)の結果待ちです。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T120723Z_0290a9d2d3ee_issue-4440-ci-48972270673"]},"pr":4475,"head":"6ddfc537023825fce6dec85a85d7726957b23db4","verification":[{"status":"passed","summary":"ruff・mypyとpush前規約テスト373件が通過"},{"status":"passed","summary":"Hydra合成3構成、公開CLIでCPU各1更新、T32・64・128のmanifest 6本の一致を確認"},{"status":"passed","summary":"関連pytestは2164件合格・8件skip。共有DATA rootに依存して失敗した出力パスのテストは独立環境で110件すべて合格"}]}