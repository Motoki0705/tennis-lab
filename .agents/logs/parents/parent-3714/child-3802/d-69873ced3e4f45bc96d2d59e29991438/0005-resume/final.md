{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3811,
  "head_sha": "d159d67e3cf770faeab616c0b2be5364e74c3ba1",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "探索端への切り詰めで生じた時間差を位置誤差に反映した。独立数値積分による30 fpsの合成軌道で、探索範囲の前後それぞれにある真の着地点を誤差区間が含むことを確認した。"
        },
        {
          "status": "passed",
          "summary": "修正HEADでV6を3構成とも再生成した。reviewed_sequenceのゾーン保留48/330、深さ保留18/226、ライン確定163/173・誤り0件。Python回帰828件、push前規約検査289件、Ruff・mypyに合格した。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "needs_parent",
      "reason": "既存のV6 valは接地高さの偏りを誤差に反映する方式の判断に使った。修正HEADでの32/36件確定・誤り0件は既知データの再照合に当たる。testは委任どおり件数のみ集計した。独立検証に使える未使用の参照データの指定、または既知valの再照合を受入証拠として扱う判断が必要。"
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "v5の保存形式からサーブコースを厳格集計に採用できることと、着弾誤差が三分割境界をまたぐ例では厳格・実用の両方が保留になることを確認した。"
        }
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "フレーム0で打点時刻を推定できない例で、絶対のネット通過時刻を保持し、打点からの到達時間を欠測にすることを確認した。推定打点が得られるケースの保存回帰にも合格した。"
        }
      ]
    },
    {
      "id": "B5",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "7.40 m付近の打点を保留とし、service_lineとmidcourtの両候補が台帳に届くことを確認した。台帳には候補の曖昧さを記録し、代表の予測値は空欄にした。"
        }
      ]
    },
    {
      "id": "B6",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "台帳と統計でイベント別のS4読取を共通化した。台帳の投影入口で旧新版の混在と同一イベントの重複を拒否し、未対応のs4_geometry.v1を除外することを確認した。"
        }
      ]
    }
  ],
  "wait": null
}