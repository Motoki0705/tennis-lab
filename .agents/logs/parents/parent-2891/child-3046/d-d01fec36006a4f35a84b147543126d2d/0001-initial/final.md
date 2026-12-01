#3046を実装し、[ready PR #3061](https://github.com/Motoki0705/tennis-lab/pull/3061) を作成しました。CIの起動を確認しました。

- Branch `codex/parent-2891-issue-3046-primary`
- HEAD `81d9bc73f9a698e6ef42a3ca614ee26611867d57`

mainのCIとKnowledge libraryを2分周期で監視し、失敗テスト・SHA・run・候補PRを担当親へ通知します。担当を特定できない場合は同じrepoの全担当親へ要約します。同じ署名の失敗をまとめ、後続SHAで同じテストの合格を確認すると回復を記録します。開始前の取消は未知として保持します。

新規テスト9件、既存の収集・配送回帰29件、規約テスト413件とpre-commitが通過しました。fake Actionsでは完了から約130秒で通知を記録しました。一時stateでの実run再生は時間上限に達しましたが、[失敗run 46515158845](https://github.com/Motoki0705/tennis-lab/actions/runs/46515158845) と候補PR #3031の記録を確認しました。

timerの有効化は人間判断です。実運用の通知時間・失敗区間・別PRへの波及attempt数をmerge後に測れるよう、[READMEに計測手順](https://github.com/Motoki0705/tennis-lab/blob/81d9bc73f9a698e6ef42a3ca614ee26611867d57/.agents/ops/ci_watch/README.md#運用開始後の再計測)を記載しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}