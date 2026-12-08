PR #3725 のマージ後、実環境でblockerの直送が動きました（PR #3739: blocker 6件が作成ワーカーへ渡り、全件修正、親の操作なしでマージ）。その後に #3721 の範囲の不具合を1件見つけました。新しいPRで直してください（Issueは閉じていますが、同じ子の続きとして扱います）。

## 観測（2026-12-07、世代 000093-7ff074e11a37、親 #3700・子 #3722）

- 親は `receive-worker` で子 #3722 のワーカー結果（結果ID d2b7c81b…）を受領し、`review-request` を出した。CLIがblockerを作成ワーカーへ直送し、ワーカーの修正ターンが完了した。親には `blockers_resolved` と `completed` が届いた。
- マージ後、同じワーカーへ続きの依頼をするため `delegate --child 3722 --resume --result-id d2b7c81b… --instruction-file F` を実行すると、`applied: request_saved`、`launch_state: rejected_before_start`、`reason: worker result is no longer the latest turn`、`next_actions: [{"command": "delegate", "repeat_request": true}]` が返った。
- CLIが起動した修正ターンの結果は親の受領対象に現れず（親の記録にある #3722 の結果IDは d2b7c81b… だけ）、`blockers_resolved`・`completed` の出来事にも再開に使える結果IDがない。`receive-worker --child 3722` は進行の `completed` を返すだけだった。
- 結果として、直送で修正ターンを経たワーカーへ、親は同じセッションで続きを依頼できない。案内された「同じ依頼の繰り返し」でも解決しない。親は別の子Issueを起票して新しいワーカーに委任して回避した。

## 求める結果

- CLIが直送した修正ターンの後でも、親が同じセッションのワーカーへ続きを依頼できる。そのために必要な識別子は、親が受け取る出来事か、子を指定した照会から1操作で得られる。
- 再開できない場合の応答は、原因と、実際に通る次の操作を示す。通らない操作を案内しない。
- 上の筋書き（結果の受領 → レビュー依頼 → 直送の修正ターン → マージ → 続きの依頼）を回帰テストに含める。

並行して #3743（親CLIの応答による案内）と #3755（定期回収の規模）のワーカーが動いています。競合したら取り込んでください。直し方は任せます。
