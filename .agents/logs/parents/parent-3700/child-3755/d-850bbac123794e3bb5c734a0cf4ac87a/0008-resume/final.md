{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3767,
  "head_sha": "b551f7bee782ac6821b41c20dcb570e6b4c7fe3c",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "判断ログとワーカーログのPR作成・マージについて、送信時間が不足する場合と、試行保存の直後にSIGALRMが届く場合の計8ケースを検証。次回に公開が完了し、作成・マージは各1回だった。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "毎回同じ時間上限で回収し、再起動を挟んでも確認済みの累計が1→2→3と進むことを確認した。"
        },
        {
          "status": "passed",
          "summary": "残件を退避していない実stateの写しで、初期滞留の一巡は24回で92親の確認を終えた。各回は最大120.165秒。初回に #3700 の判断ログ421件を保存した。同じ写しで続けた次の一巡は17.850秒の単発実行で92親すべてを確認し、未確認0件だった。44親に既存の残件があり、個別エラーも記録された。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "最初の親で時間切れになり結果配列が空のケースで、CLIが `maintenance_budget_exhausted` と終了値2を返すことを確認した。運用コマンドのテストでは、systemd開始失敗時に `partial_failure` と終了値1を返した。"
        }
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "判断イベントも公開バッチもない親の閲覧ページを、別の親の判断ログ公開、対象親の `--retry`、定期回収の3入口で確認した。ワーカーログの後着時はREADME6件を修復し、原本のバイト列を維持した。実stateの写しでも閲覧ページが欠けていた4親すべてを修復した。"
        },
        {
          "status": "passed",
          "summary": "同じHEADで回帰618件、push前の規約テスト194件、pre-commit、systemd unitの静的検証に合格。計測結果と本番確認手順を既存のready PRに記録した。"
        }
      ]
    }
  ],
  "wait": null
}