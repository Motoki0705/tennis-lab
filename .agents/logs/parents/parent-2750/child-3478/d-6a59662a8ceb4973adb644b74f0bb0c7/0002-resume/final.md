M5 の固定重みを meiji-ia に配置し、BF16 の33シャードを含む LFS 35ファイルの SHA-256 とサイズを照合しました。照合リストの SHA-256 は `e0de0d62eb7dd9f486b30060b37711b1f712d10daec0a37ae36265f382538647` です。HEAD `866977d6a9b0fd82f799f7812d76b58a4517998f` の証拠を [draft PR #3479](https://github.com/Motoki0705/tennis-lab/pull/3479) に追記しました。

固定の vLLM イメージと CUDA 13.2 互換ライブラリで、CPU 上の QSA indexer・GDN の演算登録と、実 val 4件の動画入力処理を確認しました。CPU Engram 使用時の GPU 常駐重みは、MTP 無効で **66.09 GiB**、有効で **67.69 GiB** の見積もりです。CI は remux 後の MP4 の SHA-256 比較で1件失敗し、同じテストのローカル再実行は通過しました。 [CI の該当ジョブ](https://github.com/Motoki0705/tennis-lab/actions/runs/47262741027/job/144806330258)

**親に GPU の投入順の確定をお願いします。** #3474 は4件のスモークを通過し、その後 #3445 の LSF 3510 が開始しました。#3474 の64件測定が M5 スモークの開始条件です。M5 の GPU 使用は0時間で、A100 の起動、ピーク VRAM、4条件の64件計測が残っています。 [先行ジョブの記録](https://github.com/Motoki0705/tennis-lab/pull/3477#issuecomment-7401459428)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}