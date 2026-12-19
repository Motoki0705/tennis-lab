# Issue の起票

1つの目的を1件のIssueで扱う。バグ・機能・調査には[対応するテンプレート](../../../.github/ISSUE_TEMPLATE/)を選び、目的、確認方法、対象範囲を示す。研究は[研究の固定条件](../../skills/research-session/references/fixed-conditions.md)に従う。実験や委任は実験IDやワーカー名で区別する。

## ラベル

[ラベル定義](../../../.github/labels.yml) の作業種別・対象領域を選ぶ。人間の承認が必要な案件には `needs-human` を付ける。担当登録は作業Issueの形式を問わない。

通常のテンプレートは `issue:standalone` を使う。[背景補足](../issue_supplement/README.md) を使う詳細な [Issue](../../../.github/ISSUE_TEMPLATE/06_context.md) と [研究](../../../.github/ISSUE_TEMPLATE/04_research_theme.md) では、ワークフローの対象を示す既存の `issue:parent` を使う。補足の状態はworkflowが更新する。手動で省略するかは人間が決める。過去のラベルやIssueを一括変更しない。

[format.py](format.py) はPRのMarkdownと補足対象の本文・既存タイトルを読み取る。過去のチェックリストは記載があれば検査する。[evidence.py](evidence.py) は保存済みの記録専用Issueを誤って担当しないための判別に使う。
