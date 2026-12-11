#4370 の評価入口を `src.tasks.event_vlm.rl_readiness` に統合し、生成・token entropy・採点を順に実行して再開できるようにしました。旧入口を削除し、`d2a1933344cbd9528d25ed6bfd1fc462a19e4fd0` にコミットしました。周辺テスト131件と pre-commit が通過しました。

未学習 M2 の基準計測は meiji-ia の LSF **4298** で実行中です。固定 pilot の7,168 completion 中、1,600件の保存を確認しました。先行の4297は計測ラッパーの起動不備で停止し、消費した90秒も8時間の上限に計上します。[子Issueの進捗記録](https://github.com/Motoki0705/tennis-lab/issues/4370#issuecomment-7618138156)

基準計測の完了・Drive照合と、push前の規約テストを独立ジョブに引き渡しました。計測結果を受けて最適化し、4モデルの pilot、全 val の所要時間見積り、knowledge 記録、PR 作成まで進めます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T105710Z_63a56732541c_rl-readiness-4370-baseline","20261211T105915Z_d4b74e32399b_rl-readiness-4370-prepush-integration"]},"pr":null,"head":"d2a1933344cbd9528d25ed6bfd1fc462a19e4fd0","verification":[{"status":"passed","summary":"統合CLI、再開、固定seed、採点と周辺のpytest 131件に合格"},{"status":"passed","summary":"対象HEADのpre-commitでRuffとmypyに合格"}]}