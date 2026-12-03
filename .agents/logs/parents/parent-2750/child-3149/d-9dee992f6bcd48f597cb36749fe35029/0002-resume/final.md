`curated-3146-v2-r1` の5つのmanifestを照合し、固定48件と追加24件の二重監査・裁定を完了しました。標本のSHA-256は `b1f9f1db332cc4d517459324224fe6ab0118fc2f5abf21e47336711c69b8ee81` です。

- 固定標本で出典の支持と必要条件・例外の保持をともに確認できたのは6／48件でした。Nは2／23件、Mは6／46件です。出典数の基準を満たした必須セルは両版19／34でした。
- 採用標本51件で重大欠陥10件、必須ゲート違反は延べ11件でした。除外・保留18件のうち、適用範囲を限定すれば残せる候補が5件あり、うち3件は自動検査による除外でした。
- 出典で確認した条件247出現のうち197、例外60出現のうち55が台帳から欠落していました。4件・5出典箇所の棚卸しが一部未確認です。

判定の一致件数、個別裁定、費用、改修案8件を[knowledge草稿](https://github.com/Motoki0705/tennis-lab/blob/fbbdd3af043e999acce2bcfb5cd215d654fe15a7/knowledge/nodes/event_vlm/000005-run-i3149-domain-corpus-review.md)に記録しました。改修案の採否と再レビューは未実施で、学習による下流効果は未検証です。

[draft PR #3256](https://github.com/Motoki0705/tennis-lab/pull/3256) の公開HEADは `1e2fc1878dedcb3fc881e27cc8d93fe9b3b01ca3` で、push前の規約テストは223件通過しました。`main` を取り込んでknowledgeの採番重複を解消したローカルHEAD `fbbdd3af043e999acce2bcfb5cd215d654fe15a7` では、関連pytest 42件とknowledge検証が通過しました。新HEADの規約テストを登録済みです。通過後に同じdraft PRへpushし、実行証拠を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T103800Z_73e9381b2d5a_corpus-review-round1-final-prepush"]}}