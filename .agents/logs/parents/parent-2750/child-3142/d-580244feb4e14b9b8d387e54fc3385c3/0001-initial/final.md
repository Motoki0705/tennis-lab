教師生成ツールを `codex/parent-2750-issue-3142-primary` の `f1c17745ab0683586be3dcfc4a55603334da2009` にコミットしました。盲検生成、独立裁定、監査と再監査、試行・使用量の記録まで実装しました。学習用には、個別監査と `for_training=True` の検証を通った教師を保存します。[実行手順](https://github.com/Motoki0705/tennis-lab/blob/f1c17745ab0683586be3dcfc4a55603334da2009/src/tasks/event_vlm/teacher/README.md)

V4 trainの903候補から40件を選び、10並列のpilotを投入しました。内訳はoracle 23件、上流候補17件で、少数クラスと `no_event` 候補3件を含みます。共有入力は前後各1秒、8 fps、cam0・cam3、640×360としました。pilotは確認時点でローカル資源枠を待機中でした。

関連pytestは35件合格し、pre-commitのruff・mypyも通過しました。実データのval/test候補が描画前に拒否されることも確認しました。push前の規約テストは独立ジョブで実行しています。両ジョブの結果を受けて、監査結果、映像付きの例、全件費用の外挿を確認し、draft PRに残します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T043655Z_21df7cf1dbbc_i3142-teacher-pilot","20261202T043818Z_bc633ef839c2_i3142-teacher-prepush"]}}