前版 `337d4f9b1bce8fde0cc89bafd3b47c2ee2b17421` で、候補の validation 11 本すべてが E015 と SHA-256 で一致し、関連 pytest 245 件が通りました。 [#3403 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3403#issuecomment-7374127739)

push 前の規約テストで落ちた設定監査を修正し、設定テストからローカルのモデル資産への依存も外しました。現在の HEAD `f59c1b6d16fe86a254eafd01faf4e77732a2f49a` で、関連 pytest 93 件、変更モジュールの設定監査、pre-commit が通りました。この HEAD での規約テスト一式と候補・基準の照合は未完了で、PR は未作成です。

親には、同じ PR で次の2点を修正してよいか判断をお願いします。

- `PlacementClip.config()` に、公開済み設定に欠けている新設8項目だけを無効値で補う互換処理を加える。現在は基準の override なし再生が validation 11 本すべてで止まります。
- `StageRecorder.finish()` で、GVHMR 保存区間外の保持フレームを扱う。現在はそのフレームで root が有効になると、角運動の診断が例外になります。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}