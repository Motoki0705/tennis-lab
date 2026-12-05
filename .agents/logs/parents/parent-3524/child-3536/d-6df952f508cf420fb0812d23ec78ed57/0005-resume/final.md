{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3539,
  "outcome": "needs_parent",
  "head_sha": "e79dbdb3bbc1e3eab2b921fb95f2795c707dc20f",
  "summary": "CIの2件は、親CLIの状態ファイル読み取りと動画バッチのリソース計測で失敗しました。関連する実装とテストはPRの基点と同一で、失敗した2ケースはローカルの単独実行で通過しました。",
  "verification": [
    "CIの完全ログを照合し、親CLIの registry.json での file_unlinked と、動画バッチでの .writing-* 一時ディレクトリに対する FileNotFoundError を確認しました。",
    "親CLIの失敗ケースは同じCIのネイティブバイナリを使って成功しました（17.68秒）。動画バッチの失敗ケースも成功しました（20.36秒）。",
    "動画バッチの計測処理では、一時ディレクトリが走査直前に移動すると同じ FileNotFoundError が伝播することを確認しました。",
    "調査結果をPRに記録しました。追加のコミット・push・CI再実行は未実施です。https://github.com/Motoki0705/tennis-lab/pull/3539#issuecomment-7433753126"
  ],
  "parent_request": "同じHEADでCI run 47489176078の失敗ジョブを再実行してください。再発した場合は、該当する共有処理の修正を別Issue・PRで扱う判断をお願いします。"
}