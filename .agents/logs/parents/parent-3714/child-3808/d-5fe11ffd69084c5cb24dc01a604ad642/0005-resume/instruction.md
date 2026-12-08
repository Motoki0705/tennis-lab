## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3833}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "248b8de0c2ee88146e278577cd62e27fc0b24c86",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3833
      ],
      "title": "注釈ありのクリップ内勝者が親の受入条件の44点に届かない",
      "detail": "#3714 と #3798 は train・val 58点で44点以上の勝者確定を求めています。#3815 の提出記録と #3834 の点別 CSV を照合すると、確定から保留に変わったのは train の `clip_026` だけで、新たに確定した点はありません。#3815 で得点台帳と一致していたこの点は、今回の reviewed_sequence と annotated_sequence の両方で `service_box_side_unknown` となり、各43点でした。#3833 は指定の main の挙動を維持しています。全段再計測の結果で、親の完了条件が1点未達と確認できました。 [#3798 の点別記録](https://github.com/Motoki0705/tennis-lab/blob/248b8de0c2ee88146e278577cd62e27fc0b24c86/knowledge/runs/run-i3798-meiji-v6-whole-clip-outcomes/reviewed_sequence-points.csv#L26) [今回の点別記録](https://github.com/Motoki0705/tennis-lab/blob/5590dd3764f3b710f5eec2211497ed3fbcd1d9a8/knowledge/runs/run-i3808-meiji-v6-remeasurement/measured/point-comparison.csv)",
      "related_prs": [
        3815,
        3834
      ]
    },
    {
      "id": "B2",
      "prs": [
        3833
      ],
      "title": "`--complete` の出力マニフェストに以前の成果物が混入する",
      "detail": "既存の `OUT` と新しいコンテナ名を指定すると、`scripts/prepare_meiji_v6_analytics.sh:42` は既存ディレクトリを受け入れ、178行目は配下の全通常ファイルを今回の出力としてハッシュ化します。例えば標準構築で `OUT/reviewed/statistics.json` を作った後に同じ親ディレクトリを渡すと、今回の `build-v6.sh --prepare` はそのファイルを更新せず、新しい統計は `OUT/reviewed_sequence/statistics.json` に出ます。両方が新しい `outputs.sha256` に載り、旧い統計もハッシュ照合に通ります。また、同じ `OUT` で再実行してマニフェストの書き直し前に失敗すると、前回のマニフェストが残ります。提出された新規ディレクトリでの成功実行と、DB 作成までで終了する既存シェルテストでは、この混在を検出できません。 [準備スクリプト](https://github.com/Motoki0705/tennis-lab/blob/248b8de0c2ee88146e278577cd62e27fc0b24c86/scripts/prepare_meiji_v6_analytics.sh#L132) [標準構築の出力](https://github.com/Motoki0705/tennis-lab/blob/248b8de0c2ee88146e278577cd62e27fc0b24c86/src/tennis_web/deployment/build-v6.sh#L162)",
      "related_prs": [
        3834
      ]
    },
    {
      "id": "B3",
      "prs": [
        3833
      ],
      "title": "QA が reviewed_sequence 方針と異なる GT 版を受け入れる",
      "detail": "GT v2 を使って監査した reviewed_sequence 方針と、同じ ingest の GT v1 を `--gt-release-sha256` で指定すると、`db_qa/__main__.py:144–151` は v1 で台帳を作ります。スナップショットに v1 だけがある場合も、既定選択で同じ経路を通ります。`facts/readings.py:72–76` が照合するのは ingest と `statistics_mode` で、方針の `training.inputs.outcome_gt.gt_sha256` は検査しません。そのため、v2 で監査した方針のまま、v1 の終了原因やサーブ結果を教師にできます。実コードから抽出した版選択と採否の検査を合成入力で実行し、構成名や ingest の不一致は拒否され、GT SHA の不一致は両方の検査を通ることを確認しました。CLI 全体の再実行は未実施です。 [QA の版選択](https://github.com/Motoki0705/tennis-lab/blob/248b8de0c2ee88146e278577cd62e27fc0b24c86/src/tasks/event_vlm/db_qa/__main__.py#L141) [台帳の照合](https://github.com/Motoki0705/tennis-lab/blob/248b8de0c2ee88146e278577cd62e27fc0b24c86/src/tennis_scene/analytics/facts/readings.py#L72)",
      "related_prs": [
        3799
      ]
    },
    {
      "id": "B4",
      "prs": [
        3833
      ],
      "title": "統計セルの前後比較に split 別の結果がない",
      "detail": "#3808 は構成ごとに train・val・test 別の前後比較を求め、test は件数に限定しています。記録側の `compare.py:558–591` は試合全体のセルを比較し、`by_split` は全構成で `null` を設定します。例えば reviewed_sequence の厳格統計で変わった1,079セルについて、提出結果からは train・val の内訳や test の件数を確認できません。標準統計が試合単位であることは記録に明記されていますが、比較結果は受入条件にある split 別の範囲を満たしていません。 [比較実装](https://github.com/Motoki0705/tennis-lab/blob/5590dd3764f3b710f5eec2211497ed3fbcd1d9a8/knowledge/runs/run-i3808-meiji-v6-remeasurement/compare.py#L558) [提出集計](https://github.com/Motoki0705/tennis-lab/blob/5590dd3764f3b710f5eec2211497ed3fbcd1d9a8/knowledge/runs/run-i3808-meiji-v6-remeasurement/measured/report.md)",
      "related_prs": [
        3834
      ]
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261207T234317Z_f972af8ad762_i3808-review-b2-b3-regression",
        "name": "i3808-review-b2-b3-regression",
        "state": "failed",
        "exit_code": 2,
        "duration_seconds": 85.027,
        "log": "[local path]",
        "log_excerpt": "rg: regex parse error:\nerror: unclosed group"
      },
      {
        "job_id": "20261207T234317Z_93a3c426122a_i3808-review-b2-b3-prepush",
        "name": "i3808-review-b2-b3-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 243.432,
        "log": "[local path]",
        "log_excerpt": "..............................                                           [ 61%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 63%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 78%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 296 passed in 238.65s (0:03:58) ========================\nPre-push pytest exited 0 in 243.26s"
      }
    ]
  }
}