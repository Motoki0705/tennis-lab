push前検査で失敗した3件は、CLI入口の配置が原因でした。入口を `scripts.analysis.curate_domain_corpus` に移し、`curated-3146-v2` の5つのmanifestが同じSHA-256で再生成されることを確認しました。関連pytest 63件とpre-commitは通過し、HEAD `d215e8367cb4c48b66ee42287bcad295c2c49101` でpush前検査を再起動しました。

教材生成・独立検査14回は費用上限内でした。生成終了後の調整を含む入力累計は65,712,835 tokenとなり、cache込み上限を超えた経緯を記録しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T073751Z_6abd2fa5a9a3_tennis-corpus-curation-prepush-retry"]}}