## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T012438Z_49adbae089b7_corpus-r3-source-collection",
      "name": "corpus-r3-source-collection",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 6.379,
      "log": "[local path]",
      "log_excerpt": "du-tennis-occlusion-2026 held unknown 0 invalid robots.txt path\nuga-pedb-volley held unknown 0 robots.txt HTTP 403\nuga-pedb-rules held unknown 0 robots.txt HTTP 403\noak-underarm-start excluded deny 0 robots.txt prohibits collection\nkoyama-soft-tennis-occlusion-2023 held allow 0 document HTTP 302. Review the redirect destination separately\nitf-coaching-volley-405 held - 0 anonymous access or terms/permission evidence is incomplete\njsta-2026-umpiring-notice acquired allow 9 "
    }
  ]
}
