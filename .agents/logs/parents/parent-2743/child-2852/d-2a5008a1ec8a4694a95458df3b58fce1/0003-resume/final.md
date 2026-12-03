PR #2865 の競合をローカルで解消しました。`run-i2743-player-motion-d0` を **111 → 113** に振り直し、`.sequence` を113に更新しました。統合後のHEADは `592dce384cc72f5bf7d1441081b128e357353151` です。採番行を除くノード本文と再現用ファイルの一致を確認しました。

再現パス検査は全638参照を通過しました。`kg_validate` は、取り込んだmainにある `run-i2741-meiji-ball-evidence` と `run-meiji-body-placement-diagnosis` の112番重複1件で停止しました。採番規則では登録済みノードの番号は不変です。この重複の修復方針を親に判断してもらう必要があり、pushとPR本文の更新は保留しています。

CPU再検証は起動済みです。統合HEADと前回検証HEADの記録を照合し、mainで移動したソースは記録に対応する固定版を使って、診断表・表示・PC2を再現します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T075011Z_cf835471589f_i2852-d0-verify-merged"]}}