#4771 の続きです。前回の報告（HEAD fe6e2aa03、PR #4777）は親が確かめました。PR #4493 はまだマージされていません。そこで、#4493 のマージを待たずに正式レビューへ出せるよう準備します。

**事情**
- PR #4493 は正式レビュー第6回の指摘を直したところです。作成セッションの手元のコミット 8cb5dddde がありますが、まだ push されていません。同じ git の object store から読めます。
- PR #4777 の変更ファイルは、main（c9f6e388a）とも 8cb5dddde とも重なりません。親が `git merge-tree` で、どちらとも衝突しないことを確かめました。
- E: では、#4493 の作成セッションが外部4件を作り直しています。別の担当の pytest も動いています。そのため pytest は `-n 2` 以下にしてください。空きメモリが 12 GiB を切ったら、空くまで待ってください。

**頼むこと**
1. PR #4777 の branch を、いまの main に rebase して push してください。
2. 8cb5dddde と PR #4777 を合わせた木で、両方の境界テストを流してください。対象は `tests/integration/tasks/ball_detection/test_external_windows.py` と `test_edge_targets.py`、および ball_detection の unit です。
   - 使い捨ての worktree を `.claude/worktrees/` の下に作り、終わったら消してください。
   - この合わせた木は push しないでください。
3. 座標の規則を書いた README（`src/tasks/ball_detection/data/README.md`・`data/datasets/README.md`）の変更案を、8cb5dddde の版を基にした patch として作り、worktree の outputs に置いてください。
   - PR #4777 の branch では、まだこの2つを編集しないでください。#4493 と書き込みを分けるためです。
4. いまの README の記述が、PR #4777 のコードの挙動と食い違う箇所があるかを報告してください。#4777 を先にマージした場合に、#4493 のマージまで README が古いまま残る範囲を判断するためです。
5. rebase 後の HEAD で全体 CI を起動してください。同時期の main の CI も起動して、PR 固有の失敗が0件かを比べてください。
   - push したターンでは wait を報告しないでください。

**データ**: 前回と同じく、Web・TrackNet・Meiji は読み取り専用です。digest が変わっていないことも確かめてください。

**報告**: `needs_parent` で次の4点を報告してください。親はこれを見て、#4777 の正式レビューを #4493 と並行して起動するかを決めます。
- 新しい HEAD
- 合わせた木のテスト結果
- README の patch のパスと要点、および4の食い違いの有無
- CI の比較
