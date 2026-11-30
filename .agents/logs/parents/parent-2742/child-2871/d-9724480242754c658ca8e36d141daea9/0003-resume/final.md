PR #2874のHEAD `84f671cdb7655c4dc895bd57c301296905057004` で、全19件のcheckが成功しました。結果はPR本文に追記しました。 [PR #2874](https://github.com/Motoki0705/tennis-lab/pull/2874)

- CI 16件すべて成功。前回失敗した `CPU tests (7)` と集約check `Python` も通過しました。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46241667936)
- `knowledge` と `knowledge-webui` が成功し、再現パス検査の通過も確認しました。 [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/46241667916)
- PR labeler 1件成功。

マージ済み診断bundleを直接使う再現経路で、`repro.sh verify` は24ファイルのSHA-256が一致しました。`kg_validate.py --check-summary --base-ref origin/main` はエラー・警告0件、`kg_repro_paths.py` は638参照で欠落0件でした。関連pytest 37件とpre-commitのruff・mypyも通過しました。validation 11 clipの再実行では集計値、出力ハッシュ、4視点MP4が前回と一致しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}