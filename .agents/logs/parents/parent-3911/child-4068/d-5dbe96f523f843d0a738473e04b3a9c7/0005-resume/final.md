未学習 `m2-base` の取得・SHA-256 照合・E: 正本登録が完了しました。11ファイル、9.34 GBです。#4067 が使える配置先とファイル別 SHA-256 を #4068 に記録しました。 [配置・照合記録](https://github.com/Motoki0705/tennis-lab/issues/4068#issuecomment-7555685767)

A1 と混合 SFT の BF16 を CPU で統合し、登録値と照合するジョブを開始しました。混合 SFT が一致すれば、同じジョブで Run A の統合候補を作成します。D: への配置は完成版の実測容量で判断します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T151319Z_59ee62a9d4ad_i4068-merge-mvp-bf16"]},"pr":null,"head":"3e6d455681345af37623c9f7140d00393a7d2ca9","verification":[{"status":"passed","summary":"m2-baseの全11ファイルと登録SHA-256 8a380278d0e2dd4ed030869add6de07df161a4b77275a533b29ac488fc878f45を照合し、E:正本をstorage-tierで登録"},{"status":"not_run","summary":"A1・混合SFTのBF16統合と登録値照合、Run A統合候補の作成を実行中。D:配置は完成版の容量確認後"}]}