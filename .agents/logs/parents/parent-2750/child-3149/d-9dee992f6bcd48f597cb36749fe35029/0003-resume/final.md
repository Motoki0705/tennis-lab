Round 1の固定48件・追加24件の二重監査と裁定を完了し、[draft PR #3256](https://github.com/Motoki0705/tennis-lab/pull/3256)を更新しました。branchは `codex/parent-2750-issue-3149-primary`、公開HEADは `fbbdd3af043e999acce2bcfb5cd215d654fe15a7` です。

対象版は `curated-3146-v2-r1` で、5 manifestのSHA-256はすべて指定値と一致しました。標本のSHA-256は `b1f9f1db332cc4d517459324224fe6ab0118fc2f5abf21e47336711c69b8ee81` です。 [manifest固定値](https://github.com/Motoki0705/tennis-lab/blob/fbbdd3af043e999acce2bcfb5cd215d654fe15a7/knowledge/runs/run-i3149-domain-corpus-review/manifest-pins.json)

| 指標 | N | M |
| --- | ---: | ---: |
| 学習行数[local path] | 77／19,536 | 96／24,025 |
| 固定標本の正確性 | 2／23 | 6／46 |
| 知識密度（1,000本文token当たり） | 1.792（35 ID／19,536） | 1.665（40 ID／24,025） |
| 出典数を満たす必須セル | 19／34 | 19／34 |
| 完全重複の余分な行／繰り返しの知識IDリンク | 0／77・25／60 | 0／96・59／99 |
| 採用合成標本の教育的構成 | — | 1点11件・2点15件 |

固定48件全体で、出典の支持と必要条件・例外の保持をともに確認できたのは6件でした。独立判定は必須ゲートで352／360、8軸の評点で470／576が一致しました。採用51件では重大欠陥10件、ゲート違反は延べ11件でした。主な欠陥は抜粋での成立条件の脱落、合成文への逆側ラベルの付与、研究結果の適用範囲の拡大です。

除外・保留18件のうち、適用範囲を明示すれば残せる候補は5件で、うち3件は自動検査による除外でした。出典から拾った条件247出現中197、例外60出現中55が台帳から欠落し、4件にまたがる5つの出典箇所が一部未確認です。個別裁定と改修案8件を[knowledge草稿](https://github.com/Motoki0705/tennis-lab/blob/fbbdd3af043e999acce2bcfb5cd215d654fe15a7/knowledge/nodes/event_vlm/000005-run-i3149-domain-corpus-review.md)に記録しました。

最終HEADで関連pytest 42件（追加9件）、knowledge検証、push前規約テスト223件（353.85秒）が通過しました。実装コミットのpre-commitも通過し、PR CIの起動を確認しました。判定役12セッションの使用量は入力6,906,236、cache除外入力1,192,828、出力368,885 tokenでした。統合担当の完了済み2ターン分は、別集計でPRに記載しました。 [PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46864561330)

親には改修案の採否と `fixer` への割り当てをお願いします。条件・例外の台帳化、抜粋と正例ラベルの照合、研究結論の範囲確認（案1・6・7）を優先としました。改修版を受領後、同じ固定標本で再検証します。pilot CPTと学習による下流効果は未検証です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}