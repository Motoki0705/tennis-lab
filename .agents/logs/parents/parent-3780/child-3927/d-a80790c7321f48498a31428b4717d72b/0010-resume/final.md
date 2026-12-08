{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3936,
  "head_sha": "15a6849e55caa9ebea7b0185fc7dd69efa901709",
  "responses": [
    {
      "id": "R2-B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "丸めで隣接クリップが同じ元動画フレームを共有する場合に準備を拒否した。実データ69本の276カメラ区間は分割間の重複0件で通過した。"
        },
        {
          "status": "passed",
          "summary": "修正HEADを同じready PRにpushした。対象pytest 16件、pre-commit、push前規約テスト272件が合格した。"
        }
      ]
    },
    {
      "id": "R2-B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "試合目録から独立採点6本を選んだ。test内の対象変更を受理し、valにある採点ラベルは拒否した。実データ6本のSHA-256は前回の準備結果と一致した。"
        }
      ]
    },
    {
      "id": "R2-B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "meiji.manifestとmeiji.gt_dirsをそれぞれ新キーと混在させた回帰テストで拒否を確認し、試合入力のみの設定は通過した。"
        }
      ]
    },
    {
      "id": "R2-B4",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "別試合の登録IDと固定録画のSHA-256不一致を個別に拒否した。実データのRAW 4本を照合し、再シリアライズした公開目録のSHA-256は固定SFTと一致した。"
        }
      ]
    }
  ],
  "wait": null
}