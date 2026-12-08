[PR #3932](https://github.com/Motoki0705/tennis-lab/pull/3932) の本文を `Closes #3785` に更新し、親の2段階の実行方針を反映しました。[記録専用PR #3941](https://github.com/Motoki0705/tennis-lab/pull/3941) には対象一覧、dry-run、適用スクリプト、E側の既存497ファイルを保全してから常駐ミラーに切り替える手順を収録しました。記録版 `29290bad` で実行結果が保存済み出力と一致し、knowledge の検査も通りました。

第2段の回収見積りは **D側336.25 MiB、E側159.62 GiB** です。E側に残る85.21 GiBは、対象外の5ディレクトリにある別名28,099件と照合しました。人物pose固定採点では、人間が6クリップを承認し、重ね描き動画24本を目視で採用しました。手入力の座標・box・マスクは0件です。固定bundleの削除後は、採点器に別の固定入力が必要です。

`main` のWikiガイド削除を取り込み、#3932 の競合をローカルの `fe7adda55` で解消しました。更新版のpush前検査を独立ジョブに登録しました。結果が成功したら、同じブランチへpushして検証結果をPRに追記します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T060734Z_ae9e4ab09f56_issue-3785-prepush-fe7adda55"]},"pr":3932,"head":"bb300bdb8b62298d39741486de7d4a6b10cdb326","verification":[{"status":"passed","summary":"記録専用PR #3941 のHEAD 29290bad20f50f111f19aba2962f915658927008で両段dry-run、人物pose固定入力6,844画像、E側の別名28,099件を照合。kg_validateとkg_repro_pathsも合格"},{"status":"not_run","summary":"実装PRのローカル更新版 fe7adda55e4024415a3a7667c5aed7499effd665 のpush前検査は独立ジョブで結果待ち"}]}