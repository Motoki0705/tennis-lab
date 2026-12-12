廃止対象の4学習経路と専用CLI・設定・テスト・READMEを整理し、注釈側の継続学習への接続を削除しました。長系列で使っていないモデルと設定は、参照箇所とknowledgeのrunをPRに記録しました。検証したHEADは `58c997e925b91398e526d395ece7ab298c07b0a2` です。 [PR #4475](https://github.com/Motoki0705/tennis-lab/pull/4475)

- 削除した入口とimportの `rg` 検索は該当なしでした。長系列DPT・queryとConvNeXt heatmapは、削除前と同じHydra設定で合成でき、合成フレームデータでCPU各1更新を確認しました。
- 関連テスト40件、push前規約テスト373件、ruff・mypyが合格しました。初回CIで見つかった旧 `hybrid` 参照2件は修正し、最終CIのJUnitでも合格を確認しました。
- 最終CIの失敗・エラー215件は、比較したmainとテストID、結果区分、時刻を除いた失敗要約が全件一致しました。PR固有の失敗は0件です。ローカル比較では親CLIの2件が一時展開先のネイティブ実行ファイル解決で先に失敗したため、この2件の原因照合にはGitHub Actionsを使いました。 [最終PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/48978466146) · [main CI](https://github.com/Motoki0705/tennis-lab/actions/runs/48975704692)

**親判断が必要です。** 全体pytest合格は未達です。mainの既存障害の解消を待つか、今回の比較結果を根拠に先へ進むかを判断してください。マージ後は、統合先コミットの確定と続行指示を受けて、削除済み参照、3構成のCPU更新、全体CIの状態を確認します。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4475,"head":"58c997e925b91398e526d395ece7ab298c07b0a2","verification":[{"status":"passed","summary":"削除対象の入口とimportのrg検索は該当なし。未使用モデル・設定とknowledgeのrunをPRに記録"},{"status":"passed","summary":"3構成のHydra設定が削除前と一致し、長系列DPT・queryとConvNeXt heatmapがCPU各1更新を完了"},{"status":"passed","summary":"関連40件、push前規約373件、ruff・mypyが合格。旧hybrid参照を修正した2件は最終CIのJUnitでも合格"},{"status":"failed","summary":"全体CI 48978466146の失敗・エラー215件はmain CI 48975704692と全件一致。PR固有の失敗は0件。全体pytest合格条件の扱いは親判断"}]}