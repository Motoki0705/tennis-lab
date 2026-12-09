E:に4モデルのBF16と3モデルの配信用LoRAを配置し、登録SHA-256とstorage tierのファイル別SHA-256が一致しました。A1はknowledgeの `14571772bb20…`、Run Aは混合SFTの起点 `1d16819aa226…` を確認済みです。Run Aの配信用adapterはrank 32です。対象テスト52件とpush前規約テスト278件に合格しました。 [#4068のパス・照合ログ・来歴カード](https://github.com/Motoki0705/tennis-lab/issues/4068#issuecomment-7557300850)

**配信先の判断をお願いします。** BF16の4版だけで36.65 GBあり、D:の物理空き34.66 GBに対して1.98 GB不足します。

- **全4版をE:から配信**。同じ重みファイルの先頭4 GiBの直接読み込みは中央値24.03秒でした。
- **`m2-base` だけD:に配置し、残り3版はE:を使用**。D:へ9.34 GB置くと空きは約25.32 GBです。同じ4 GiBの読み込みは中央値1.65秒でした。 [容量と読み込み時間の実測](https://github.com/Motoki0705/tennis-lab/issues/4068#issuecomment-7556662181)

D:への配置とE/D間の照合は方針決定待ちです。PRは未作成です。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":null,"head":"92bf5761256358c88ed33f99c25734a833be5e24","verification":[{"status":"passed","summary":"E:の4版をindexし、BF16・LoRAのCLI出力とstorage tierのファイル別SHA-256が一致"},{"status":"passed","summary":"E:のcheckpointとknowledgeから4モデルの来歴カードを再生成し一致"},{"status":"passed","summary":"対象テスト52件とpush前規約テスト278件に合格し、リモートHEADも一致"},{"status":"not_run","summary":"D:はBF16だけで1,984,934,090 B不足し、配信先の判断待ちのためD:配置・E/D照合は未実施"}]}