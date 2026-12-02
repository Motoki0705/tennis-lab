#3275 の取得・選別と群監査の標本抽出を実装しました。#3266 のマージ後に `main` へ載せ替え、`codex/parent-2750-issue-3275-primary` の `297b6fa3ccacb6eeb971e303486965bc2cf2bd55` で関連pytest 104件とpre-commitが通過しました。

CC BY論文48件と既存収集版の予備選別では、監査前のtrain候補が **226,308 token** でした。内訳は英語硬式196,866、日本語硬式3,379、英語ソフト16,334、日本語ソフト9,729 tokenです。Meijiのval/test 22クリップ・GT 44件と既存の保留15節を照合しました。教師説明ファイルと追加の既知評価セットは未確認です。

Wikipediaはカテゴリ表の転送が途中で切れたため、公式ダンプの索引で題名候補を絞り、取得した記事内のカテゴリを使う方式に切り替えました。日英の取得ジョブが稼働中です。取得結果を統合した時点で母集団と標本のハッシュをコミットし、監査費用の見積もりを確認します。群監査、審査後の計数、push前規約テスト、PR作成が残っています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T154854Z_df9863be5b96_wide-wiki-ja-title-resume","20261202T154322Z_f394f4aeac2f_wide-wiki-en-article-resume"]}}