レビュー指摘2件を修正し、同じ branch `codex/parent-2756-issue-2782-primary` に push しました。キャッシュ identity 表と検証結果も更新しました。 [PR #2791](https://github.com/Motoki0705/tennis-lab/pull/2791)

新 HEAD は `2450ab936cca6813e5047ca20cc5e346f58c1aad` です。

- 公開前に終端ノードの宣言、成果物参照、`SceneResult` の版を照合します。v2・v3の双方向の不一致を拒否し、既存の公開ポインタと成果物を保持することを確認しました。
- `model_identities` の import を定義元へ統一しました。追加点検で見つかった `json_value` と `write_json_atomic` の旧転送も削除しました。

回帰テスト2,497件、Ruff・mypy、wheel 内の互換manifest全12件のバイト照合が通過しました。frozen V4 の監査では69 clipの時刻と829ファイルのハッシュが一致しました。CI は新 HEAD で実行中です。 [CI 実行結果](https://github.com/Motoki0705/tennis-lab/actions/runs/46211810991)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}