# 自律親の起動

末尾の `bootstrap_input` が指すJSONを開き、親番号、repo、二つのstateの場所、候補と根拠を確認する。
[自律親](../../skills/parent-session/references/dispatch.md) の入口からこの予約を受理する。担当中の判断は [parent-session](../../skills/parent-session/SKILL.md) を使う。
待機・終了時は同じ親の `workflow-report` の出力から `schema_version`、`state`、`reason`、`resume_condition` の4キーを取り出し、最終文のJSONにする。bootstrapのprivateパス・session IDは公開しない。
