#2784 の ready PR を作成しました。人物系コンポーネントと骨格三角測量を `components/people/` に集約し、旧9パスを削除しました。先行 #2794 のブランチをベースとし、キャッシュ identity の差分と再計算範囲をPR本文に記載しました。 [PR #2803](https://github.com/Motoki0705/tennis-lab/pull/2803)

- ブランチ `codex/parent-2756-issue-2784-primary`
- HEAD `af7a451b953281caca90aa9919225d128e36da8e`

#2791 取り込み前の横断回帰は1,790件すべて通過しました。取り込み後は #2784 の差分が同一であることを確認し、アーキテクチャ境界18件、SceneResult v5関連76件、Ruff・mypy が通過しました。有効な旧参照と pipeline 内の循環 import は0件です。

実動画のGPU再推論と実運用ストアの再計算は未実施です。PR CI は実行中です。 [CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46217839562)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}