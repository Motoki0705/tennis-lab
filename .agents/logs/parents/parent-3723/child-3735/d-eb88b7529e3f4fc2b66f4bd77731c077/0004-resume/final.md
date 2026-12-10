{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3741,
  "head_sha": "1af5de4c54dfddbaad1a8c62c79512e6f87645e8",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "初回のHerdr取得失敗時はAPIが roster_verified: false と agents: null を返し、画面は担当件数を「未確認」と表示した。取得に成功して名簿が空の場合は0件と表示した。"
        },
        {
          "status": "passed",
          "summary": "push済みHEADで掲示板テスト755件と規約テスト194件が通過し、pre-commitも通過した。実ブラウザ検証にはローカルのPlaywright 1.65.2とChromium 159を使用した。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "Herdrが終了値0で agents: [null] を返す回帰テストで、名簿更新がHTTP 503となり、最後に取得した名簿と稼働中の宛先への要対応が保持された。"
        },
        {
          "status": "passed",
          "summary": "修正版を実データで確認し、応答待ちの要対応2件・履歴67件、配送の問題の要対応0件・履歴55件、人間への質問2件を確認した。"
        }
      ]
    }
  ],
  "wait": null
}