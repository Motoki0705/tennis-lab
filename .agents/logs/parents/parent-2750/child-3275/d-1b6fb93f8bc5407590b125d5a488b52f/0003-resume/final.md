#3275 の `wide-3275-pilot` に、日本語Wikipedia 294記事、英語Wikipedia 2,353記事、CC BY論文48本、既存収集版27資料を取り込みました。公式カテゴリ表の転送がタイムアウトしたため、同じ版の公式索引と記事内カテゴリで対象を絞りました。既存版からは選定済みの章節原文を使用しました。 [取得・選別の実測](https://github.com/Motoki0705/tennis-lab/blob/d190099f76934095ca359133fca65d7396f2236c/knowledge/runs/run-i3275-wide-text-pilot/intake-metrics.json)

11,596節を自動選別し、train候補は399,999トークンになりました。硬式は日本語108,996・英語261,517、ソフトは日本語10,928・英語18,558です。審査後の量は未確定です。

標本と判定資料のSHA-256を `d12eb0ae8629d624762b2c1dd4a84bd1495167c9` で事前登録し、854節の初回判定と100節の独立再判定を起動しました。受入監査まで進む場合の見積もりは、入力21,471,336（キャッシュ除外3,578,556）、出力725,400トークンで、各上限内です。 [監査の事前登録](https://github.com/Motoki0705/tennis-lab/blob/d190099f76934095ca359133fca65d7396f2236c/knowledge/runs/run-i3275-wide-text-pilot/comparison-registration.json)

branch `codex/parent-2750-issue-3275-primary` のHEADは `d190099f76934095ca359133fca65d7396f2236c`。main取り込み後に関連pytest 115件が通過（4.06秒）し、knowledge検査はエラー・警告0件でした。変更コミットのpre-commitも通過済みです。初回監査の結果を受けて受入可否と実測費用を確定します。push前の規約テストとPR作成は未実施です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T182345Z_285e7becd5bb_wide-review-comparison"]}}