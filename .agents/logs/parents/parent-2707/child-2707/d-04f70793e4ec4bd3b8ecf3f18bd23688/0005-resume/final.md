前回は、分岐後に進んだ `origin/main` をナレッジ検証の比較基準に指定したため、後から追加された10ファイルと採番が削除扱いになりました。試験マージではすべて保持され、このブランチのナレッジ差分は追加のみと確認しました。

記録コミット `f6a65386196e49495d000f497376f9217b948c92` を対象に、共通祖先 `45cae67a4cb37680463e123d14fa5aef82141927` を基準とするナレッジ検証と、前回 push 以降の記録差分に対する pre-push テストを再登録しました。両方の成功を確認してから push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T185100Z_a8a954877859_temporal-baseline-evidence-ancestor"]}}