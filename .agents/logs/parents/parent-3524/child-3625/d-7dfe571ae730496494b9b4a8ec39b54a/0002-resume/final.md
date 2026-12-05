#3625 の [ready PR #3650](https://github.com/Motoki0705/tennis-lab/pull/3650) を作成しました。WASBの実行経路、V6の選手ID作成CLI、LOCO、結論済みの球3D診断を削除しました。親の判断に従い、直接注釈と共有コートの検証に使う `baseline.py`・`court.py` と共通部品を残し、参照検索の例外をPR本文に記載しました。

- ブランチ `codex/parent-3524-issue-3625-primary`
- HEAD `0e2436413814a1128a6398259994a51fbeadb0ea`
- 関連pytest 89件、PostgreSQL 17を含むanalytics 747件、prepush 440件、Ruff・mypyが通過しました。
- 固定V6 `clip_000` の356フレームで保存観測と公開SceneResult v5の10配列が一致しました。4視点の再三角測量と選手IDも照合しました。

[GitHub CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47536353908) は実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}