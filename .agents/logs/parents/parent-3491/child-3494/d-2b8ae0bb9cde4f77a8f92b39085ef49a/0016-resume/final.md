C23 の照合で旧 C21 の投影ハッシュと一致せず、push を保留しました。ローカル HEAD は `dd821c2f6d3adc5305755d506a86a9c465781aa5` です。レビュー5件の修正と検証結果を記録しました。 [PR #3502](https://github.com/Motoki0705/tennis-lab/pull/3502)

現行投影の SHA-256 `d1ad10bb07aad1e0e2602d11d328a148e470f4a07c625692a18dd7609bb00038` は #3490 の対照と一致しました。旧固定値との差は、C20 の変更で観測を保持するようになった train の clip_055 の不支持候補1件です。読み取り専用監査では69点・93試行・364支持遷移が一致しました。統計世代の照合には未到達です。 [C20 の変更](https://github.com/Motoki0705/tennis-lab/pull/3439)

C18 の再採点は **5/69、46/69、35/62、8/9** を再現し、開発条件も固定ハッシュと一致しました。両モードの baseline は2回の採点が一致し、実行版の欄をそろえるとレビュー前とも一致しました。関連 pytest 104件、PostgreSQL 25件、push 前の規約テスト297件、Ruff・mypy が通過しました。

旧 C21 の完全一致は C23 の固定版 `06cf6afc4aa018f0d5ea90584bb928667d7cbb56` の実行証拠を採用し、現行版は今回確認した差分を記録する形で、指摘4を受け入れてよいか判断をお願いします。 [固定版の照合記録](https://github.com/Motoki0705/tennis-lab/blob/79c6c604a85a3be2c14df5baee201c7e8e6c7c3f/knowledge/runs/run-i3449-sequence-error-propagation/README.md#新しい専用dbでの照合)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}