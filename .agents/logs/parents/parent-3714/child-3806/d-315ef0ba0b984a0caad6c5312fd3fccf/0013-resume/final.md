{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3826,
  "head_sha": "b22a8f9a6043c3ebf531b90f1772773a632f9533",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "3D有効マスクが真でも、支持サンプルの直接観測が2視点に満たない場合は打球候補を保持する回帰が通過。固定V6のclip_016でも、直接観測0視点の846と後続の853を保持し、勝者が保留になることを確認した。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "生座標と異なる補正打点を使ったPostgreSQL回帰で、C3、S4、保存時刻、打者帰属が同じ小数フレームと打点を参照することを確認した。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "両候補で最近傍の選手が同じでも、別の選手が到達できる近接した二打球を保持する回帰が通過。二打目の速度変化が小さい人工軌道で確認した。"
        }
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "欠測とフィット不成立の区間・理由が保存されることを確認した。3Dが連続していても残差が過大な区間を含む場合、C3がtrajectory_residual_too_largeで保留する回帰が通過した。"
        }
      ]
    },
    {
      "id": "B5",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "専用PostgreSQLで、旧V3と補正版の混在を取り込み行の作成前に拒否し、保存済みの混在もread_factsで拒否することを確認した。最終HEADで単体・回帰896件、PostgreSQL 10件、規約テスト296件、Ruff・mypyが通過した。"
        }
      ]
    },
    {
      "id": "B6",
      "status": "needs_parent",
      "reason": "clip_008の403・416は0.217秒離れ、416の直接観測は1視点です。clip_021の422も1視点で、両組とも候補を保持しました。同じHEADでtrainの既決25点の勝者と終了原因を維持し、確定バウンドは66/66件一致しました。物理打球の重複は8件残り、新規の勝者確定は0点です。今回のval・testは件数のみ確認しました。直接観測の要件を維持したうえで、確度付けと根拠の保全を今回の採用範囲とするか、重複解消と勝者の増分を含めて採用を保留するか、親の判断が必要です。"
    }
  ],
  "wait": null
}