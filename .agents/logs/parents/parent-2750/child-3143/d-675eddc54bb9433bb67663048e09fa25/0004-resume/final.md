#3143の設計正本と収集・整備基盤をpushし、ready PRを作成しました。`Closes #3143` とCIの起動を確認しました。 [PR #3189](https://github.com/Motoki0705/tennis-lab/pull/3189)

- ブランチ `codex/parent-2750-issue-3143-primary`
- HEAD `8848c159b611e480d11d0418964a2eadb05cf8ec`
- 規約テスト425件成功（317.11秒）、関連pytest 37件成功（4.56秒）。pre-commitのRuff・mypyと `uv lock --check` も通過しました。
- 実資料4件を再処理し、79区画を抽出しました。完全一致・近似候補は0件で、原文は非公開のローカル領域に保存しています。

硬式の規則資料は #3145 で決定し、Codexの実費は後続pilotで計測します。CIの結果確認と統合レビューは親へ引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}