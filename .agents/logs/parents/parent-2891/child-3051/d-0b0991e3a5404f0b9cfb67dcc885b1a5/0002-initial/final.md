#3051 の実装を push し、ready PR を作成しました。[PR #3070](https://github.com/Motoki0705/tennis-lab/pull/3070)

- ブランチ `codex/parent-2891-issue-3051-primary`
- HEAD `fd5b08a2c6797b97da1c907e90732df69615d68f`

`.venv/bin/python -m scripts.ci_metrics.prepush` で変更パスに応じた規約テストを実行できます。通常 PR と major 修正の共通指示に、push 前の実行、結果の報告、選択漏れの記録を追加しました。

- 本 PR の差分では148件が成功し、pytest の実時間は54.62秒でした。
- #2851・#2874 の過去の差分で、確認した失敗6ノードすべてが選ばれました。追加9件を含む関連テスト104件と pre-commit も通過しました。

ソース変更時の規約テスト一式の所要は未計測です。実運用での再計測手順は PR に記載しました。PR CI は進行中です。[CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46578190555)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}