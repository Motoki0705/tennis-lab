境界ごとの停止条件を実装し、両方の ready PR を更新しました。

| PR | 完全な HEAD |
|---|---|
| [実装 #2977](https://github.com/Motoki0705/tennis-lab/pull/2977) | `8952f4e5b270d7bede82a4b59b8ff4823ea6d8f9` |
| [記録 #2978](https://github.com/Motoki0705/tennis-lab/pull/2978) | `9b9d5d9e8f0845bbec88be40f458ee44d494d84d` |

oracle は1クリップ1点の宣言に従い、C3 の保留理由を保存して A/B に分岐します。矛盾のあるサーブ観測は絞り込みから外し、信頼できる観測で候補が空になれば停止します。observed は区間の成立やサーブ順に疑義があれば停止し、後続を `score_chain_interrupted` にします。回帰テストで両方の挙動と、境界の欠落・不一致や未知の保留理由の拒否を確認しました。

| Meiji v5 の全69クリップ | 真のスコアを含む 前 / 後 | 単一スコア一致 前 / 後 | ゲーム数の単一一致 前 / 後 | 停止 / 中断 | ゲーム・スコア系の上下限 / 算出不可 |
|---|---:|---:|---:|---:|---:|
| oracle | 69 / 69 | 27 / 26 | 56 / 55 | 0 / 0 | 18 / 6 |
| observed | 4 / 4 | 2 / 1 | 4 / 4 | 1 / 64 | 0 / 24 |

observed は test の `clip_004` で `contact_side_unknown` により停止しました。区間の判定を C3 に委ねるため未分割映像に近い条件で、評価素材は切り出し済みの69クリップです。split 別の結果と oracle を主としたセル比較は両 PR に記載しました。

**検証**は analytics 単体419件（12.81秒、前回比+11）、PostgreSQL 結合40件（42.22秒）、境界検査48件（73.95秒）が成功しました。Ruff・mypy・pre-commit、両 `db check`、パス検査657参照、knowledge 検証811ノードも通過しました。記録 HEAD からの再現は oracle 41.93秒、observed 42.07秒で、両 JSON が記録とバイト一致しました。両 PR の CI は起動済みです。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}