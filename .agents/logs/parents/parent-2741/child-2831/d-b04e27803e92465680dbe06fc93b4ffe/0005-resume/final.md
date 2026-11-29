正式レビューのmajor 2件を `codex/parent-2741-issue-2831-primary` にpushし、検証記録を更新しました。新HEADは `9c54c0a3b04e1054912e5e897a41f6a3046c7e67` です。 [PR #2837](https://github.com/Motoki0705/tennis-lab/pull/2837)

- `0a4b6131d` で2D採点と三角測量の画像境界を共通化しました。平滑化前後の画面外出力は欠測として扱い、件数を `out_of_frame` に記録します。境界の回帰テスト1件が通過しました。
- `9c54c0a3b` で両paired入口に幾何inventoryと `split` を必須にし、適格clipの完全一致を検証します。両側欠落・片側欠落・余分なclip・同数の別split混入を検証する8件が通過しました。

構成監査2件を含む全82件が256.78秒で通過し、両コミットでRuffとmypyも通過しました。実データ69件の共通幾何を58.54秒で再生成し、保存済みmanifestとバイト単位で一致しました。新HEADのCIは実行待ちです。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46228786902)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}