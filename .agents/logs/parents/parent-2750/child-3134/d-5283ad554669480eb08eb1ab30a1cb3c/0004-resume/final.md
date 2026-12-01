PR #3153のmajor修正を同じブランチの `8d554bcd540707512132354ada65457c828d06d8` にコミットしました。CPT文書とSFT回答は、呼び出し側のテキストに制御IDが含まれると `ValueError` で停止します。コードが付けるEOSは、文書または回答の末尾に1個だけ残ります。

4モデルの実tokenizerで、指摘の4 IDを両経路が拒否することを確認しました。単体8件・結合8件はすべて成功し、pre-commitも通過しました。実行時のadded tokenはM1/M2/M3/M4で41・33・138・33件あり、全件が拒否対象です。

記録PR #3155の更新は `5c03ba167d85eaa99db59c5a335ad71d678e3bd0` にコミットしました。ナレッジ検査は成功し、再実行した動画48条件と2画像入力4件のtoken数・入力hashが保存結果と一致しました。両PRへのpushは規約テストの完了後に行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T161241Z_8d9869489fb1_vlm-control-token-prepush"]}}