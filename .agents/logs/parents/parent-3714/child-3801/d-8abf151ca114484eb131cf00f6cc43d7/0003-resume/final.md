{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3809,
  "head_sha": "b2b56500a7d6aa17de0b32e95c622f48a64d0e52",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "PostgreSQLのclip_012で、facts exportとfacts readのcourt_pair・scoring_team両方に補完範囲[18,20)が出ることを確認。V6と#3752の併合プレビューでも保存済みの範囲と一致。"
        },
        {
          "status": "passed",
          "summary": "焦点テスト9件、Ruff、mypy、pre-commit、push前の規約テスト425件が成功。広域回帰の896件が通過し、失敗2件は変更前のmainで再現した。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "合成局面で欠落中のサーブからserver_pairとwinner_pairが両方確定することを確認。固定V6のannotated_sequenceをCLIで再取り込みし、新規スコープとv2の入力ピンを確認した。このV6で両フィールドの値と件数は一致した。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "同一クリップにv1とv2を保存したPostgreSQLテストで、export・打者帰属・台帳・統計帰属がv2を選び、別クリップのv1も読めることを確認した。"
        }
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "QAスナップショットが失効した割当を引用する位置世代を除外し、再生成後は新しい世代だけを読むことを確認。V6ではnet_zone_player_countがtrain 1→192問、val 0→54問。#3752の併合プレビューでも同数だった。"
        },
        {
          "status": "not_run",
          "summary": "記録PR #3810 はmainとノード番号207が重複しており、記録側の再採番と新HEADでの検証が残る。状況を実装PRに記載した。"
        }
      ]
    }
  ],
  "wait": null
}