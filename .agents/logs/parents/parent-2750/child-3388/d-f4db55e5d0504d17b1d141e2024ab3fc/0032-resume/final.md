入れ子2件を既存の作業ツリーで登録し、サブモジュール6件の固定コミット、追跡ファイルに差分がないこと、実行環境のチェックサムを確認しました。同じ val 64件を、`xhigh`・生成上限65,536・同時8件・バッチ上限16,384・MTP無効で **LSF 3501** に投入しました。run は `20261204T032149Z-8e76` です。[修正と投入の記録 #3388](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7400187230)

#3474・#3478でも使う共通手順には、作業ツリー展開が240秒を超えると投入前に失敗し、準備済みのツリーから再開できない制約があります。準備と投入を分ける修正案を記録しました。評価HEADは `47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9` です。[draft PR #3473](https://github.com/Motoki0705/tennis-lab/pull/3473)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T033155Z_a0c0b78e257f_eval-3388-watch-m4-thinking-retry"]}}