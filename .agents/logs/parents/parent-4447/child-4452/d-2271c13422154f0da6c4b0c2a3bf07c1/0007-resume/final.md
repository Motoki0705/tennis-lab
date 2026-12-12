LSF **4307〜4311** の5件が完了し、Drive 保存と元ファイルの SHA-256 を照合しました。全件 val の Greedy は A1 subtype **49.02%**、DB QA **29.12%**。n=8 の pass@8 はそれぞれ **84.19%**、**69.69%**でした。 [PR #4465 の結果表](https://github.com/Motoki0705/tennis-lab/pull/4465)

固定 pilot は全7,168件で生成・entropy・採点が完了しました。1024→5120 tok で打ち切り率は **56.57%→23.41%**、pass@1 は **25.96%→38.67%**、階層報酬の zero-variance は **25.00%→13.73%**でした。 [pilot の Drive 成果物](https://drive.google.com/drive/folders/1Dk2gVmBBSw5mfUrwHurjKLsBpbizvlL7)

5件の run と比較を knowledge にコミットしました。作業版 `a9041bbe6ff8885a6345ea8070438cab863221ff` の `kg_validate --check-summary`、関連テスト、push 前の規約テストは独立ジョブで検証中です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T174642Z_0d2f42dc09cf_issue-4452-results-validation"]},"pr":4465,"head":"6138841b0954b2be9387035153ed1c15ce28776d","verification":[{"status":"passed","summary":"LSF 4307〜4311が完了。全件valの両モードとpilotの出力・Drive保存・元ファイルのSHA-256を照合"},{"status":"passed","summary":"pilot全7,168件でv2の生成・token entropy・採点を確認し、#4370の1024 tok条件と比較"},{"status":"not_run","summary":"knowledgeを含むローカルHEAD a9041bbe6ff8885a6345ea8070438cab863221ff のkg_validate・関連テスト・prepushは独立ジョブ待ち"}]}