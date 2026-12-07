{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3803,
  "head_sha": "d11f1915fc4b23e4e13d571624a03e7b4a1ce6f4",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "試合設定とスコア台帳を同時に更新する操作で、保存時と中断復元時のディレクトリ同期順序を各1件検証。"
        },
        {
          "status": "passed",
          "summary": "同一HEADでRuffとmypyが合格。影響範囲の回帰271件が113.48秒、規約テスト418件が304.35秒で合格。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "原子的なディレクトリ交換の前後に中断を注入し、クリップ一覧から欠落しないことを確認。交換失敗時の旧出力保全と、実MP4の上書きも合格。編集ブラウザ回帰は先行2回の時間切れ後、新しい検証用試合で終了値0、20.29秒。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "移行前V6 DBの複製で構築スクリプトを再実行し、既存GT v2の行と69点を再利用。Web統計が移行前の出力とバイト単位で一致。旧・新ハッシュの再取込と無関係なハッシュの拒否を含むPostgreSQL回帰16件合格、77.84秒、警告1件。"
        }
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "SLCSプロファイルの既定設定でmatch_001を受理。放送映像の試合IDを明示した混合入力で、各ドメインの抽出重みを確認。"
        }
      ]
    },
    {
      "id": "B5",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "新配置の複数試合で分割、座標の縮小、他ソースとの混合を確認。同じ試合集合から単一試合を指定するケースも合格。"
        }
      ]
    }
  ],
  "wait": null
}