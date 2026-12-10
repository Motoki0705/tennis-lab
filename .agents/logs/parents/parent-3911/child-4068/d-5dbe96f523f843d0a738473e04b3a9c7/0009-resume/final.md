4版の配信元をE:の正本に揃えました。エンジン・gatewayの `checkpoint_root` とCLIの `--checkpoint-root` に `[local path]` を指定します。READMEの版追加・Run Bの手順を更新し、A1の照合対象が保管原本と同じ9ファイルであることを記載しました。 [#4068の配信設定と検証記録](https://github.com/Motoki0705/tennis-lab/issues/4068#issuecomment-7557590073)

コミット `78fa29ad2864cf093a4abd0f2a38d0e9ea910fea` では、指定先が未配置なら失敗し、配置後はBF16・LoRAとも指定先を参照することをfixtureで確認しました。対象3件は2.50秒で合格し、pre-commitのruff・mypyも通過しました。

E:のtree SHA-256再照合と、回帰テスト・push前規約テストを独立ジョブで実行中です。結果とリモートHEADを確認後、受入条件の証拠を載せたready PRを作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T160750Z_9cae1b780a54_i4068-e-only-storage-recheck","20261209T161020Z_5904ebc1de68_i4068-e-only-tests-prepush-and-push"]},"pr":null,"head":"78fa29ad2864cf093a4abd0f2a38d0e9ea910fea","verification":[{"status":"passed","summary":"配信ルートの指定とBF16・LoRAの参照パスを含むCLIテスト3件が2.50秒で合格。pre-commitのruff・mypyも合格"},{"status":"passed","summary":"E:の4版にstorage tier indexのverified監査記録を確認"}]}