改修版 `curated-3149-r1` の6 manifestは、すべて親指定のSHA-256と一致しました。旧版の再採点に使ったrubric v2とDESIGNを同じハッシュで照合し、監査出力はレビュアー側に保存しています。 [manifest固定値](https://github.com/Motoki0705/tennis-lab/blob/43bc3eca9cade60432db7fd660f05303cddcbdf4/knowledge/runs/run-i3149-domain-corpus-review/revision-manifest-pins.json)

| 独立計測 | 旧N | 新N | 旧M | 新M |
| --- | ---: | ---: | ---: | ---: |
| 知識ID／Qwen本文token | 35／19,536 | 10／6,910 | 40／24,025 | 29／10,835 |
| 知識密度（1,000 token当たり） | 1.792 | 1.447 | 1.665 | 2.677 |
| 出典数を満たす必須セル | 19／34 | 14／34 | 19／34 | 19／34 |

固定48件のうち18件に対応候補があり、30件は候補なしです。seed `314903` で新規24件を抽出し、標本をSHA-256 `42ce65732c852d2f5e0d5730c8e9279c54329cd52b83757e1cff1b3d4b316d2b` に固定しました。合成76例・29親系列を含む計110件の二重監査を起動しました。既知のMeiji評価資産と出典holdoutとの照合では、学習68行・監査110件とも一致候補0件でした。

ローカルHEAD `43bc3eca9cade60432db7fd660f05303cddcbdf4` で関連pytest 64件（今回追加2件）、pre-commit、knowledge検証が通過し、旧版のv2レポートも同じSHA-256で再現しました。二重監査の結果を受けて裁定、回帰の確認、費用の集計を行い、規約テスト後に[draft PR #3256](https://github.com/Motoki0705/tennis-lab/pull/3256)を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T204011Z_2be7751c0247_corpus-review-round2-judge"]}}