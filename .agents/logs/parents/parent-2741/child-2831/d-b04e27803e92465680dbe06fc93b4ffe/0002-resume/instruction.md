# #2831 続き: CIの構成監査の失敗を直す

PR #2837 と同じHEAD `48a841d` の旧CI（https://github.com/Motoki0705/tennis-lab/actions/runs/46223156794）で、次の2件が失敗した。新CIでも同じ失敗になる見込みなので、正式レビューの依頼前に直す。

- `tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities` — 新しい実行入口 `src.tennis_scene.evaluation.ball3d.loco_geometry:main` が実行境界の台帳と一致しない。
- `tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit` — 同じ入口が構成監査を満たしていない（実行前のパス検証と台帳登録）。

既存の実行入口が台帳・監査をどう満たしているかに合わせて、`loco_geometry:main` を正しく登録・実装する。テストや監査の基準を緩めて通さない。修正後、上の2件・#2831の関連テスト・pre-commitを通してこのbranchへpushし、PR #2837 の新HEADと検証結果を報告して、PR CI完了前に `state: "done"` を返す。
