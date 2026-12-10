{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3815,
  "head_sha": "fcf2c0d4590659ee74b2a642206c72ff2a1abb13",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "着弾窓から始まる除外打球と、30 fpsで末尾直前に水平速度が+4から−3 m/sへ反転する入力を保留。3D軌道が連続する対照は「返球なし」と確定した。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "先行サーブがインで、相手コートに2回バウンドした場合と、欠測を挟んで相手側の返球ラベルがある場合を検証。両方で後続サーブへの置き換えを保留した。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "被覆内の除外サーブ候補があれば初回フォールト仮説を維持することを確認。後続の終端を観測できない最終フレームだけに候補がある対照では勝者を確定した。"
        }
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "注釈系列とAutoで、保存順を逆にしても同点の勝者を選ばない。Autoの終了原因を観測の重みと出典付きで台帳へ投影し、同点では候補を保持して予測を保留した。"
        },
        {
          "status": "passed",
          "summary": "V6の系列保留で照合できた勝者予測は、注釈ありがtrain 3/4・val 1/1、Autoがtrain 12/13・val 2/2。旧読み出しの実測値と修正後の比較を#3816に保存した。"
        },
        {
          "status": "not_run",
          "summary": "未マージの#3799とは、同PRが撤去する旧統計の経路選択箇所で競合する。現mainに対して#3815はマージ可能。"
        }
      ]
    },
    {
      "id": "B5",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "PR HEADの回帰テストに加え、#3811のd159d67e3を合わせた一時checkoutで実際の当てはめを確認。生サンプルではサービスボックスが決まり、当てはめでは誤差幅が打点側の境界をまたぐ入力で、サーブ結果と勝者を保留した。関連7件とmypyも合格。"
        }
      ]
    },
    {
      "id": "B6",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "同一出典だった注釈ありの新規サーブ結果9件を、ローカル判定と系列の両方で保留に戻した。clip_002の終了原因はcam0原映像でベースライン後方の接地を独立に確認した。"
        },
        {
          "status": "passed",
          "summary": "最終HEADでV6の3構成を再実行。注釈あり44/58点、Auto 31/58点。新規勝者は独立照合15/15と1/1、既存確定の勝者変更0件。clip_041・clip_006は保留。点別照合と下流の差分を記録PR #3816 のHEAD 974636370780cb47ac4d846713415c8b8121c8be に更新した。"
        },
        {
          "status": "passed",
          "summary": "実装PR HEADで対象単体444件（追加18件、30.00秒）、Ruff、mypy、push前の規約テスト289件（255.33秒）が合格。記録PR HEADでナレッジ検査・再現経路検査・ファイル照合が合格した。"
        }
      ]
    }
  ],
  "wait": null
}