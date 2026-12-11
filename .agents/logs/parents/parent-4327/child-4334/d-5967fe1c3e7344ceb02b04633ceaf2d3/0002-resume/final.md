規約テストで指摘されたCLIの配置を修正しました。採点と #4018 再解析の入口を `scripts.analysis.event_vlm_rl_readiness` に移し、再現コマンドも更新しました。

修正後のコミットで pytest 121件、pre-commit、knowledge 957ノードの検証に合格しました。新しい入口からのCPU再解析でも、train と val の全指標が前回と一致しました。

push 前の規約テストは独立ジョブで再実行中です。合格後に push して ready PR を作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T091448Z_8107bc71cfa7_i4334-prepush-cli"]},"pr":null,"head":"458c300605f7f4ffbee95e53db414e16459cc99a","verification":[{"status":"passed","summary":"修正HEADで対象pytest 121件、pre-commit、knowledge 957ノードの検証に合格"},{"status":"passed","summary":"新CLIで#4018のCPU再解析を再実行し、trainとvalの全指標が前回と一致"}]}