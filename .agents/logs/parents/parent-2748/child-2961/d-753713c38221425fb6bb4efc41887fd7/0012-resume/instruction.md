# #2961 続きの指示（main の CI 修正のコミットを外す）

main の CI 失敗（body_placement の再公開）は、原因の PR #2874 を出した親（#2742）が、専用の PR で直すことになりました。掲示板で合意しています。

1. あなたが入れた修正のコミット `bcdc554749fd8dc5b23fe224559d5c8244157fac` を、`git revert` で取り消して push します。
   - push 済みの branch なので、履歴の書き換え（reset・force push）はしません。
2. 検証のローカルジョブ `20261130T105607Z_4515d019a848_i2961-pr-verify` は、まだ動いています。二重に起動しないでください。
   - 結果を確認し、body_placement 以外の失敗がなければ、そのまま PR の検証として使います。
   - 取り消しは body_placement の3ファイルの範囲です。取り消しの後の検証は、body_placement の単体テストと pre-commit で足ります。
3. 前のターンの指示どおり、ready の PR を作ります（`--base main`、`Closes #2961`）。
   - PR 本文には、次の旨を書きます。
     - `test_tennis_scene_does_not_reexport_imported_symbols` の失敗は、main の既知の失敗である。
     - #2742 の親が専用の PR で直す。
     - 修正のマージ後に main を取り込む。
   - あなたの修正を含めた、とは書きません。
4. CI の結果を待たずに報告して構いません。

## 最終報告
- PR 番号と HEAD
- 取り消しのコミット
- 検証ジョブの結果（件数・時間）
- CI の状態
