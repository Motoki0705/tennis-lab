正式レビューのmajor 4件を修正し、同じready PRへpushしました。新HEADのCIはキューに入っています。 [PR #3060](https://github.com/Motoki0705/tennis-lab/pull/3060) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46564718336)

ブランチ `codex/parent-2891-issue-3049-primary`  
HEAD `97d8b72c0d386b98769ec61c1d8f5e571c42d8a6`

- 実xdistの制御プロセスをSIGKILLし、workerの回収まで後続jobが待つことを確認しました。detached側はcgroupが空になるまで枠を保持します。
- 実xdistと照合したworker数を起動引数に固定します。`-qn8` は8枠、環境変数で2を指定した `-n auto` は2枠を予約し、旧worktreeのラッパーにも確定値が届くことを確認しました。
- 枠の保存先をLinux UIDから決め、異なる `XDG_STATE_HOME` のjobが同じ枠を使うことを確認しました。

機能・回帰88件、規約153件、pre-commitが通過しました。実運用のピーク再計測と監視サービスのOOM確認はmerge後の残件です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}