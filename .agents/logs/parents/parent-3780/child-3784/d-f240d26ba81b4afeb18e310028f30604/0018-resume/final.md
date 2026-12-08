{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3873,
  "head_sha": "2730804f487ee2f7573cdba2ba6d561ad34a36e9",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "現行writerの記述子を使う固定幾何の取り込みとフレーム0の復元の2件に合格した。"}
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "元シーンの記述子または上流配列が欠けると、目録生成と検証が失敗することを2件の回帰で確認した。実データでは69クリップの依存鎖を読み込み、36,599ファイルの目録を生成・検証した。"}
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "標準レシピの回帰でチェックポイントのファイル名とSHA-256、相対メディア参照、キャッシュ再利用を確認した。保存済み設定69件が現行の形式と一致し、再構成文書3,407件に旧収録名・公開版名・旧クリップID・絶対パスは0件だった。選手ID以外の配列2,484件はバイト一致した。"},
        {"status": "passed", "summary": "修正コミットで回帰51件が21.51秒、push前の規約テスト425件が272.05秒で合格し、pre-commitのruffとmypyも通った。"}
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "記録PR #3874 の b3c702c93d463018f3d3023b305ec6d1b673a97f で、入力を指す証跡先の拒否と同名ファイルの上書き防止の2件に合格した。実データの注釈・評価145ファイルは作業前後でバイト一致した。"}
      ]
    },
    {
      "id": "B5",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "照合後に元のAuto設定を置き換えても固定済みコピーが使われ、取り込むバイトが指定SHA-256と異なる場合は拒否されることを確認した。実データの3構成で生成が完了し、Auto設定のコピー・入力ピン・監査・方針・統計のSHA-256が一致した。旧配置の対照とWeb統計3,412セルおよび主要14表の行数・行IDも一致した。"}
      ]
    }
  ],
  "wait": null
}