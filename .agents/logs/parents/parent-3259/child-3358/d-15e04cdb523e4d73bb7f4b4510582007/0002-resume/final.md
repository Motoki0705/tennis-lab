major 2 件を修正し、同じブランチの [PR #3363](https://github.com/Motoki0705/tennis-lab/pull/3363) に push しました。新しい HEAD は `fae6c0833f7977e91daa533aa3b042a0d7684f44` です。PR 本文の「レビュー指摘への対応」に証拠を追記しました。

- **規約テストの選択漏れ。** `scripts/legacy_scene_adapter.py` の単独追加で、通常 PR の CI 計画が廃止モジュールの import 検査を要求します。そのノードを繰り延べた shard の証拠を既存の監査が拒否することも確認しました。
- **終了値 75。** `--no-resource-wait` 指定時に pytest が 75 を返した場合、予約の継承有無を問わず失敗の `1` を返します。枠不足で pytest が未起動の場合は `75` を返します。

回帰 **237 件**、規約テスト **225 件**（79.07 秒）、pre-commit が通過しました。規約テストのピークは 1,818.03 MiB でした。

同種の漏れは、テストからの参照、GitHub ラベル、エージェント文書、ライセンスリンクまで確認し、依存パスを追加しました。全リポジトリを検索する廃止スキル名の検査には選択漏れが残ります。文書レーン全体の実行頻度に関わるため、再現条件と対応範囲を PR に記録しました。

現 HEAD の CI は起動済みで、完了確認は親のレビュー進行に引き渡します。 [CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/47039005226)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}