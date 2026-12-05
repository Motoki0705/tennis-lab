# #3526 tennis_scene の棚卸し調査（読み取り専用）

担当issue #3526 の本文（具体的な変更内容・Acceptance checklist）に従って調査する。親は #3524。コード・テスト・文書は変更しない。

## 進め方
- `src/tennis_scene/README.md` と各サブディレクトリのREADME、`configs/pipeline.yaml`、`scripts/` から入口を特定する。
- import到達性は静的解析（ast で `src.tennis_scene` 配下のimportグラフを作り、入口から閉包を取る）を基本にする。`importlib`・Hydra `_target_`・文字列による動的importや、設定値で切り替わるmethod/recipeも拾い、どの設定で到達するかを明記する。解析scriptはworktree外に置かず、worktree内の未追跡の一時ディレクトリ（commitしない）に置き、パスと実行コマンドを報告する。
- 外部参照は `rg` で `src/`（tennis_scene外）・`scripts/`・`tests/`・`knowledge/`・`docs/`・`.agents/`・`apps/` 等を検索する。最終更新は `git log -1 --format='%ad %s' -- <path>`。関連openのissueは `gh issue list --state open --label "module: tennis-scene"` と各親issueの本文から判断する。
- GPUを使う実行はしない。CPUで済む軽いimport確認（`python -c "import ..."`）はしてよい。

## 返すもの
- 単位ごとの表（パス、ファイル数・行数、分類A〜D、到達する入口、主な参照元、最終更新、関連issue、削除した場合の影響）。サブディレクトリが大きく内部で分類が割れる場合（例: `analytics/`、`pipeline/`、`visualization/`、`evaluation/`）は下位単位に分けて示す。
- 簡潔化候補（重複実装・未使用の関数/分岐/設定項目・旧形式互換）の目立つもの。
- ユーザーへ提示する順序の提案（判断しやすく影響の小さいものから）と、その理由。
- 判断に人間の確認が要る点（例: どの入口を「現在のパイプライン」に含めるか）の一覧。
- 同じ表を #3526 にコメントとして残す（長ければ折りたたみ `<details>` を使う）。
- 最終行は `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}`。

## 停止条件
- 解析に必要な情報が得られず分類できない単位は、分類を「不明」として理由を書き、推測で埋めない。
