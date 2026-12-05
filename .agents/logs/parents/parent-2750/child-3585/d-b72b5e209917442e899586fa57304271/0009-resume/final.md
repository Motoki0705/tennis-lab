速度計測の集約ファイル2点を Drive に補完しました。読み戻した SHA-256 はサーバーと一致し、LSF の終了時照合も22ファイルすべてで通過しました。4構成の実測を採用します。 [#3585 の復旧記録](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7439083430)

通常評価と profile の両方で、ワークロード完了後に集約ファイルを含む出力全体を転送する経路に変更しました。回帰テストを1件追加し、関連 pytest 59件（32.19秒）と pre-commit の Ruff・mypy が通過しました。

修正コミットは `d6e29b4fedbaf10382e643aa48f4827f0dfdde28` です。環境入力は現行の `eval-3585` と一致しました。push 前の規約テストが成功したら [PR #3596](https://github.com/Motoki0705/tennis-lab/pull/3596) へ push し、A0 の非思考848件を投入します。その結果を照合してから思考848件へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T135029Z_3e1857427b1d_i3585-prepush-publish-outputs"]}}