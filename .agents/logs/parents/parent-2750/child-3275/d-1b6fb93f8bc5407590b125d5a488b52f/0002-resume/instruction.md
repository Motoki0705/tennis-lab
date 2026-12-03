## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T154854Z_df9863be5b96_wide-wiki-ja-title-resume",
      "name": "wide-wiki-ja-title-resume",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1643.809,
      "log": "[local path]",
      "log_excerpt": "ja index: 31608658 bytes\nja langlinks: 214605929 bytes\nja: 403 indexed pages in 354 ranges, 55989755 article archive bytes, frame SHA-256 9b21ddd4c04761e93af2f9dad160bf87c8aa6820a627fd3024d507257fe6ec0f\nja: checked 100/354 ranges\nja: checked 200/354 ranges\nja: checked 300/354 ranges\nja: 294 articles, a36156ff7108d89a03bead80cb111e4c105e32e68b5a1c717fe308e338a23b91"
    },
    {
      "job_id": "20261202T154322Z_f394f4aeac2f_wide-wiki-en-article-resume",
      "name": "wide-wiki-en-article-resume",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 2585.372,
      "log": "[local path]",
      "log_excerpt": "Wikimedia en range 9452266486: robots.txt request failed: <urlopen error [Errno 101] Network is unreachable>"
    }
  ]
}
