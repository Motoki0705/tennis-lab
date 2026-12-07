実装ブランチを main の `bb65d0a7fb6590872e0cf3b487cb14f4db5ba308` に合わせました。置き換え版 `56ed83f94abc96552df7d6267e79c0fde1ecf05e` はローカルの `codex/parent-3714-issue-3806-partition-evaluation` に保存しました。

**記録専用 PR #3823** に、種類別指標、既決から保留に戻った19点とその理由、物理バウンドの `certain` 84/84 を収録しました。保存表からの再集計と、knowledge のローカル検証が通過しました。 [記録専用 PR](https://github.com/Motoki0705/tennis-lab/pull/3823)

train の先行確認では、`clip_021` は422フレームの打球側を +Y に直し、428フレームの重複を C3 の入力から外す2変更で台帳と一致しました。`clip_026` は現 main で人手の列を使っても `service_box_side_unknown` で保留になりました。train 12点の最小差分を調べるジョブを登録済みです。再開後に点別の表をまとめ、結果に基づいて補正を実装・検証します。 [#3806 の進捗](https://github.com/Motoki0705/tennis-lab/issues/3806#issuecomment-7493532935)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T191943Z_e1d14ae8c2ed_i3806-minimal-changes-train"]},"pr":3823,"head":"c0640b3644e301702dd03293f7fa8fa0f5db0063","verification":[{"status":"passed","summary":"記録専用PRのHEADで58点の集計、valの未対応70行、既決から保留に戻った19点の再集計が一致。knowledge検証エラー・警告0"},{"status":"passed","summary":"現mainのtrain clip_021で最小2変更による台帳一致を再現"},{"status":"not_run","summary":"train 12点の最小差分探索は登録済み。補正規則の選定とvalの最終照合は後続"}]}