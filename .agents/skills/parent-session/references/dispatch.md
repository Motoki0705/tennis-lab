# dispatcherから起動された親

既存の予約と進行中の親の復帰に使う。新しい案件をこの手順で予約せず、[リードの開始手順](../../lead-session/SKILL.md#始める) を使う。

末尾の `bootstrap_input` は予約JSONのファイルパス。中の `parent`、`repo`、`parent_state_dir`、`dispatcher_state_dir`、候補と根拠を読む。以下の変数はこの入力から取る。**dispatcherの `--state-dir` とparentの `--state-dir` は別の場所を指す。**

```bash
tl dispatcher --parent-state-dir "$parent_state_dir" --state-dir "$dispatcher_state_dir" accept --input "$bootstrap_input"
p=(tl parent --repo "$repo" --parent "$parent" --state-dir "$parent_state_dir" --dispatcher-state-dir "$dispatcher_state_dir")
"${p[@]}" status
```

受理した予約の実行根拠と範囲を使う。人間から新たに合意を得た場合は、その発言を出典として別に確認する。担当中の判断は [親Issueの要点](../SKILL.md) を使う。

作業枠を返すときはCLIの `workflow-report` の案内に従って、再開できる条件と確認済みの証拠を残す。マージ直後に中断しても、残りの受入はマージと後確認の記録を使って判断する。終了時にsupervisorへ返す形式は [bootstrap契約](../../../ops/dispatcher/README.md#親workflowへのbootstrap契約) にある。
