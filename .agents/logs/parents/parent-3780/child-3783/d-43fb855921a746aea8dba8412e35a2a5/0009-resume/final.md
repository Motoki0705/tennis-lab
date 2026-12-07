{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3820,
  "head_sha": "0dc500c843000f15b67aba4cc6262d3f1b6d8da6",
  "responses": [
    {
      "id": "B1",
      "status": "needs_parent",
      "reason": "一時領域で54ファイルの旧版名56箇所を除去し、採用620件・除外293件・判定不能1,885フレームを照合しました。共有データの対象54ファイルとB7のレビューJSONを一緒に差し替え、記録PR #3821を更新する許可が必要です。"
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "登録済みクリップの通常のCodex注釈経路で、共通JSONの作成・再読込と、再構成コンポーネントへの観測の引き渡しを統合テストで確認しました。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "sourceがnullでも入れ替えたカメラのファイル名を拒否することを確認しました。外部ボール取り込みの既存保存形式とCLIの統合テストも通過しました。"
        }
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "旧V4が存在しないフィクスチャで、試合内の分割変更が採点対象に反映されることと、終了原因参照のダイジェスト不一致が拒否されることを確認しました。"
        }
      ]
    },
    {
      "id": "B5",
      "status": "needs_parent",
      "reason": "版別の選手IDビルドをsrcから外し、自動連結の評価を試合内の参照正解へ切り替えました。S2打者の目視ラベル111件は99件の参照一致を確認できました。3件は新追跡でトラックの位置が変わり、9件は対応IDが見つかりません。S2評価を旧追跡に固定して残すか、対応を検証する作業を追加するかの判断が必要です。"
    },
    {
      "id": "B6",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "旧アダプターの同版レコードが入った専用PostgreSQLをアップグレードし、旧結果の保持、合成済み結果の追加、再取り込みの冪等性を確認しました。専用DBとWeb APIの14件が合格しました。"
        }
      ]
    },
    {
      "id": "B7",
      "status": "needs_parent",
      "reason": "差し替えた映像やイベント証拠を拒否する回帰テストは合格しました。一時領域でレビューを証拠に結び直した結果も、旧確定版の69ポイントと項目単位で一致しました。共有のレビューJSONは更新前の形式なので、B1と一緒に差し替える許可が必要です。"
    },
    {
      "id": "B8",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "Chromiumで無効な詳細を拒否し、有効な訂正を保存したJSONがanalyticsの取り込み検証を通ることを確認しました。ブラウザ検証後のコミットで画面と取り込みコードの差分はありません。"
        }
      ]
    },
    {
      "id": "B9",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "採点とDB取り込みに共通のサービス訂正規則を適用しました。専用PostgreSQLで、ダブルフォルト以外の人手訂正も反映し、元のAI視覚観測と訂正の出所を保持することを確認しました。"
        }
      ]
    }
  ],
  "wait": null
}