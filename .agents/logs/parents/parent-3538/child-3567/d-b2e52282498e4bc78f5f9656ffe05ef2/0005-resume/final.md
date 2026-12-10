正式レビューのコード・テスト側の2件を修正し、[#3684](https://github.com/Motoki0705/tennis-lab/pull/3684) にpushしました。算出不可理由28件を日本語化し、実集計からAPI投影まで通す回帰テストを2件追加しました。ショットとサーブのE2Eも、具体的な理由の表示とポイントへの遷移を確認するよう更新しました。

- ブランチ `codex/parent-3538-issue-3567-primary`
- HEAD `9c54a99ddcffc6f1d48eaeb65fd9440aa1750580`
- デモPlaywright全115ケースは108件成功、端末別skip 7件、失敗0件でした。Python対象回帰71件、frontend単体175件、lint、型検査、API・デモビルド、pre-commit、prepush 289件も通過しました。

検証結果は [final.md](https://github.com/Motoki0705/tennis-lab/blob/9c54a99ddcffc6f1d48eaeb65fd9440aa1750580/outputs/issue-3567/final.md) とPR本文に記録しました。CIは起動済みです。[ラベル付けワークフロー](https://github.com/Motoki0705/tennis-lab/actions/runs/47629730078) は起動に失敗しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}