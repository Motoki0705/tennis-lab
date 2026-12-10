{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3749,
  "head_sha": "94bfd14e8cd0137feb2ef54843bc7a41ecefdc93",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "明治V6のA/B参照をtrain 164件・val 38件とも同一出典に分類し、独立比較0件で教師・実用の保留を確認。再集計を記録PR #3750のHEAD c65925754d83ac9e2c3c4ff7807f3748a4cd22a1に反映し、kg_validateとkg_repro_pathsに合格。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "確定得点とV4のサーブ側からsplit内の参照を構成。val・testに反対票を置いたfixtureでtrainの参照が一致し、V6の場面出力でもA/Bアンカーが各記録と同じsplitに属することを確認。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "初回サーバーがA・Bの両fixtureで、得点台帳のチームを系列の表記に変換し、最初にサーブしたペアの参照値がAになることを確認。"
        }
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "系列の開始がe1でGTの開始がe2のfixtureで、保存済みの紐付け拒否に従い、同じpoint_idのe2にもサーブ番号・結果の予測を付けないことを確認。受理済みの紐付けでは予測を保持。"
        }
      ]
    },
    {
      "id": "B5",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "着弾窓内の判定が内外に割れる場合と窓が欠測する場合の保留を確認。固定V6では全窓の根拠が揃わないtrain 2件・val 1件を保留。厳格の確定6,897件と統計全10,060セルが先行版と一致。"
        }
      ]
    },
    {
      "id": "B6",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "専用PostgreSQL 17の合成データで、状態ディレクトリと接続を変えても同一・別方針の再採点を拒否することを確認。中断した予約の再採点とレシートを削除するダウングレードも拒否。明治V6のtestは件数のみ。"
        }
      ]
    },
    {
      "id": "B7",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "同じannotated_sequence内でmatch_defaultの方針をgt_idへ適用すると拒否されることを確認。V6両構成の方針は再導出でバイト一致し、対応する構成で読み出せた。push済みHEADで回帰865件、規約検査289件、Ruff・mypy・pre-commitに合格。"
        }
      ]
    }
  ],
  "wait": null
}