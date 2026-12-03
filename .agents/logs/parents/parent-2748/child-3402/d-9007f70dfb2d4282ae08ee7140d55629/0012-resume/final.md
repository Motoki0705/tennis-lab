#3402 の正式レビュー major 4件と README の指摘を、既存の2件のPRに反映しました。凍結ファイルと登録時の test 採点結果は原本として保存し、測定後の監査を追記しました。

| PR | ブランチ | 完全な HEAD |
| --- | --- | --- |
| [#3427 実装](https://github.com/Motoki0705/tennis-lab/pull/3427) | `codex/parent-2748-issue-3402-primary` | `f460b011d137c21352e4b2fc857cf14818b5e870` |
| [#3429 記録](https://github.com/Motoki0705/tennis-lab/pull/3429) | `codex/parent-2748-issue-3402-record` | `b9942cb68bcc4dc91a0000fc934d6c0e7cd1e188` |

- **C17照合**では、除外単位とイベントの所属先を公開IDに解決して比較するよう修正しました。保存済みの11条件・22境界は全件一致しました。
- **ゲーム率**では、同一 split 内の帰属保留をC5に残しました。開発合算・train・val・test の636スコープで、セル・分母・P/F/U/N の変更はいずれも0件でした。
- **目視打者**は、V6に一意対応した110打球（val 60、test 50）を保存済み推定から採点し、372集計を記録しました。test分は登録時の採点後に補った記述項目です。
- **採点ラベルの分離**は、合成テストと固定V6のE対照 seed 42で確認しました。固定入力58本・両境界の推定ハッシュが一致し、合成テストは一時的に入れた subtype 選別の回帰を検出しました。 [監査記録](https://github.com/Motoki0705/tennis-lab/blob/b9942cb68bcc4dc91a0000fc934d6c0e7cd1e188/knowledge/runs/run-meiji-v6-error-propagation/README.md)

対象テスト58件と、push前の規約テスト99件（実装）・188件（記録）が通過しました。図表23点と凍結ファイルのハッシュも一致しました。記録PRは main で使用済みの番号192との重複を解消し、C22のノードを193に採番しました。

最終確認時、#3429 の CI は成功、#3427 の CI は実行中でした。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}