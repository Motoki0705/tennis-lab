#3874 の作業ブランチにマージ済みmain `37a95d577e7652db01e98c88579e83bb662b190c` を取り込み、knowledgeノード `000219` を追加しました。整合性検査は927ノード、再現パス検査は765参照が通りました。

Webの構築・集計コードと依存定義は、前回の実測版から差分が0件でした。統計3,412セルと主要14表の行IDの比較結果を、検証中の目録ハッシュが一致した時点で引き継ぎます。

マージ済みmainで `match_001` の目録と69クリップを再検証する読み取り専用ジョブを登録しました。結果を受け取り次第、記録を確定して #3874 にpushし、PR本文と #3784 のコメントを更新します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T051602Z_8b05e811ea6c_scene-store-post-merge-main"]},"pr":3874,"head":"b3c702c93d463018f3d3023b305ec6d1b673a97f","verification":[{"status":"passed","summary":"新規ノード000219を含む927ノードと765件の再現パス参照が合格"},{"status":"passed","summary":"マージ済みmainとWeb実測版の構築・集計コード、設定、依存定義の差分は0件"}]}