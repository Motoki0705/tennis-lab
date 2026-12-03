#3145のpilot途中結果です。独立出典6件（ソフト4件、硬式2件）から46章節・21,360 tokenを選び、台帳に除外7件と保留1件の理由を記録しました。検証器で原文のSHA-256を照合し、学習層が空であることを確認しました。 [集計・検証結果](https://github.com/Motoki0705/tennis-lab/blob/239f5827e930c8370074adb4fb5a1f37a10b0818/data/tennis_domain_corpus/pilot-3145-v1/collection-audit-initial.json)

34必須セルのうち、現時点で出典の条件を満たしたのはソフトの用語・用具・戦術の3セルです。硬式の規則に使える公式出典は0件で、ITF・USTA・Tennis Australiaの経路は利用規約に基づき除外しました。 [#3145の判断](https://github.com/Motoki0705/tennis-lab/issues/3145#issuecomment-7328602764) · [USTA規約](https://www.usta.com/en/home/about-usta/who-we-are/national/usta-terms-of-use.html) · [Tennis Australia規約](https://www.tennis.com.au/about-us/reports-publications-national-policies/conditions-of-use)

検証コードは `codex/parent-2750-issue-3145-primary` の `239f5827e930c8370074adb4fb5a1f37a10b0818` にコミット済みです。pytestは47件成功、固定モデル資産が必要な既存8件はスキップしました。追加5件とpre-commitは通過しています。

日英6担当の候補探索は共有ローカル資源の空き待ちです。結果を受け取ったターンで候補の利用条件を再確認し、取得・費用集計・push前検証を経てdraft PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T005616Z_30f2527fcf44_corpus-3145-source-discovery"]}}