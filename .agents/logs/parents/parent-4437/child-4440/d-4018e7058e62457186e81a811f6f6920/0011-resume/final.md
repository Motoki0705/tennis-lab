マージコミット `d344ba867ece36e87c61b497dc2c10993032184e` の確認を完了し、結果をPRに記録しました。 [PR #4475](https://github.com/Motoki0705/tennis-lab/pull/4475#マージ後の確認)

- PR本文と同じ `rg` で、削除済み参照は0件でした。
- 長系列DPT・query、ConvNeXt heatmapのHydra合成結果は削除前と一致し、合成フレームでCPU各1更新を確認しました。
- マージ後CIは失敗・エラー216件で、比較用mainの215件は全件一致しました。差分の1件は、#4500で共通テスト補助がClaudeにも `max` を渡すようになり、許可設定 `xhigh` と合わなくなったことが原因です。#4475のマージ直前でも同じ失敗を再現したため、**#4475に起因する新規失敗は0件**です。 [マージ後CI](https://github.com/Motoki0705/tennis-lab/actions/runs/48991085656) · [比較用main CI](https://github.com/Motoki0705/tennis-lab/actions/runs/48975704692) · [PR #4500](https://github.com/Motoki0705/tennis-lab/pull/4500/files)

検証用ブランチとworktreeは削除済みです。CIの結果は引き続き参照できます。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4475,"head":"ea04e15427e06247d2e99764a630c2d8c6a42d1e","verification":[{"status":"passed","summary":"統合先d344ba867ece36e87c61b497dc2c10993032184eで削除参照のrgが0件"},{"status":"passed","summary":"統合先でHydra合成3構成が削除前と一致し、長系列DPT・queryとConvNeXt heatmapがCPU各1更新を完了"},{"status":"passed","summary":"マージ後CIの比較で#4475に起因する新規失敗は0件。差分1件は#4500に由来し、マージ直前のmainで同じ失敗を再現"},{"status":"failed","summary":"全体CI 48991085656は既存215件と#4500由来1件で失敗。内訳と再現結果をPRに記録"}]}