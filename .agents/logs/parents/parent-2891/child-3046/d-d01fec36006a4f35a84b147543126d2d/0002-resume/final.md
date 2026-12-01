正式レビューのmajor 5件を修正し、同じ[PR #3061](https://github.com/Motoki0705/tennis-lab/pull/3061)へpushしました。新HEADのCIは実行中です。

- Branch `codex/parent-2891-issue-3046-primary`
- HEAD `340a284c77e6fe2ed545c4c0ad79abb48d1dca4c`

一部のログが欠損しても判明済みの失敗を通知し、欠損ジョブを個別に再取得します。観測をfirst-parent順に再評価することで、合格が遅れて届いても回復と再発を記録します。CPU shard移動時の重複通知を抑え、収集エラーは同じファイルの収集証拠で回復を判定します。agyは回復済みを含む全未受領通知を確認できます。

監視E2E 16件、回帰30件、規約280件とpre-commitが通過しました。実際のCPU artifactから合格node 2,567件を照合しました。合格要約の追加は、個別結果の既存証拠がないKnowledge libraryのpytestジョブに限りました。

#3058は確認時点で未マージです。timerの有効化と実運用の通知時間・波及件数の再計測はmerge後に残っています。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}