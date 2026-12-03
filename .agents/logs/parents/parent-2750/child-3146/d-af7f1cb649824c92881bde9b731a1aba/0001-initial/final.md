`curated-3146-v1` のclean層を生成しました。独立原資料26件・125章節を保持し、定型行19件を除去しました。原資料単位でtrain 22・dev 2・test 2に割り付け、明治4カメラのval/test 22クリップとGT 44ファイルとの一致は0件でした。#3142の教師説明は照合用ファイルが未提供です。

clean manifestのSHA-256は `e63b478c3b8798228dd7eaae5e82edd762cd76e50498ee275de9061f2e216d05` です。関連pytest 53件とpre-commitが通過しました。実装は `codex/parent-2750-issue-3146-primary` の `ffdec7c2483e6d033f1405fab578f66d77c001a5` にコミット済みです。

規則・打法・用具の3領域で、知識項目と教材の生成・独立検査を起動しました。試行結果で除外率と知識ID当たりの費用を確認してから、残りの領域、N版・M版、記録とPRへ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T052500Z_835fd8940247_tennis-corpus-curation-pilot"]}}