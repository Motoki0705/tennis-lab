[PR #4863](https://github.com/Motoki0705/tennis-lab/pull/4863) を ready で作成しました。push 前規約テストは210件合格です。

CPU ジョブ4649は M2 の全317問を検査後、記録処理のエラーで停止しました。保存済み結果を照合し、出力枠不足が0問であることを確認しました。修正後の CPU ジョブ4650で残る3モデルを検査中です。

全モデルの検証に成功した場合のみ、M2 の排他 GPU ジョブを上限177分で投入します。再開後に投入結果と残予算を確認します。VPN は `started: false` です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261220T082321Z_68bedef83d75_i4854-cpu4650-verify-first-submit"]},"pr":4863,"head":"71ad951fc06f76a3f0fb45652c91e6a6c3093956","verification":[{"status":"passed","summary":"関連pytest 54件、pre-commit、push前規約テスト210件に合格。規約テスト374.93秒、終了値0"},{"status":"passed","summary":"GitHubとmeiji-iaで対象HEAD、ビルド入力、manifestを照合。VPN started=false"},{"status":"failed","summary":"CPU LSF 4649はM2の展開完了後、記録用jqの予約語エラーで終了値3。原因特定・修正済み"},{"status":"passed","summary":"4649の保存済みM2結果を全317問照合。最長5595 tok、出力枠不足0問"},{"status":"not_run","summary":"CPU LSF 4650の残る3モデルとDrive照合、条件付きM2 GPU投入の結果待ち。4モデルの本評価・比較・knowledge記録は未完了"}]}