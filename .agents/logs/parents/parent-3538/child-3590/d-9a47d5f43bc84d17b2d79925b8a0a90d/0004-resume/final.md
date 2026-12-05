レビュー3件の修正を [PR #3626](https://github.com/Motoki0705/tennis-lab/pull/3626) に push しました。HEAD は `8bba1095e65ff952e23878cdfeac54f9f28263e2` です。

1. ミス率とショット行で同じ判定を使い、V6 の S4 参考判定124打球を照合しました。`s-50` のロング判定も集計の分子 ID と一致しました。
2. 集計・`side` フィルタ・`hitter.side` を打球単位の帰属に統一し、未解決と根拠の矛盾で `null` を返すことを確認しました。
3. 軌道235件と座標欠測1件を打球 ID ごとに照合しました。軌道の欠落と入力版の変更をそれぞれ注入し、照合が失敗することを確認しました。

V6 全2,136セルが一致し、Python 145件、フロントエンド13件、型検査、pre-commit、prepush 290件が通過しました。新 HEAD の GitHub CI は起動済みで、完了確認は親に引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}