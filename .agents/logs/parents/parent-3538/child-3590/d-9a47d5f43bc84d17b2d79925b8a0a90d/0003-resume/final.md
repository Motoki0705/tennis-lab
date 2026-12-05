#3626 のレビュー3件に対応し、`8bba1095e65ff952e23878cdfeac54f9f28263e2` にコミットしました。

1. ミス率とショット行で同じ判定を使い、`outcome` に結果・出典・確定か参考か・保留理由を返します。結合テストで、S4 のロング判定とミス率の分子の打球 ID が一致しました。
2. `hitter.side` と `side` フィルタを打球単位の帰属に統一しました。帰属が未解決の打球と、クリップ間で根拠が矛盾する打球を検証しました。
3. V6 照合に、打球 ID ごとの軌道の有無と入力版の比較を追加しました。軌道の欠落と版の書き換えを注入した単体テストで、照合が失敗することを確認しました。 [契約の補足](https://github.com/Motoki0705/tennis-lab/issues/3590#issuecomment-7438983085)

旧 HEAD の CI で失敗した2件を含め、Python 145件、フロントエンド13件、型検査、pre-commit が通過しました。実 V6 照合と prepush の結果確認後に、同じ PR へ push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T135410Z_d7c54b254e49_v6-shot-review1","20261205T135410Z_6c7dd317b816_prepush-shot-review1"]}}