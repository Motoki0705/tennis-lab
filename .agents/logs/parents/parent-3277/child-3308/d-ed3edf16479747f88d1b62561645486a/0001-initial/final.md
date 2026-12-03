E010 の無向肩軸の残差を実装し、validation ジョブを起動しました。

- 実装 `codex/parent-3277-issue-3308-e010` の `523cee1ea8e88dd19f73d7c846c00f382478b0be`
- 事前登録 `095e236f72d9a2a9bc5298aff1e7794d64e1bca5`。肩のみ σ=10°・20°、肩と腰 σ=20°。登録 JSON は実験ブランチと同じリポジトリの専用ローカル ref に保存しました。
- 関連 pytest 186 件と pre-commit が通過しました。初回ジョブは設定テストを修正するため無効対照の再生中に停止し、候補の設定値を維持して再投入しました。

無効対照のバイト一致、3 条件の採否判定、腰・肩の参照との比較はジョブ完了後に集計します。設定の根拠と実行記録は [E010.md](https://github.com/Motoki0705/tennis-lab/blob/523cee1ea8e88dd19f73d7c846c00f382478b0be/outputs/e010/E010.md) に保存しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T045351Z_cb2baa5f08f1_e010-validation"]}}