---
name: research-session
description: 人間が起動した研究issueを担当する。評価と予算を合意し、既存の親CLIで仮説検証を反復する。研究記録、独立した外部知識の取り込み、成果の検証と終了・再開に使う。
---

# 研究セッション

人間が [研究issueのテンプレート](../../../.github/ISSUE_TEMPLATE/04_research_theme.md) で研究対象を指定し、
親AIを起動してこのskillでの担当を指示する。担当・委任・レビューには
[parent-session](../parent-session/SKILL.md) を使う。親は合意した範囲で仮説と実験順を決める。

| 場面 | 参照先 |
|---|---|
| 担当開始、評価・範囲・予算の合意や変更 | [固定条件](references/fixed-conditions.md) |
| 研究ループの子の作成、仮説選択、実験ワーカーの起動、結果の判断 | [研究の進め方](references/loop.md) |
| 実験・失敗・費用の記録、draft PR、確定した知見の保存 | [研究記録](references/records.md) |
| 実測がどの主張を支えるか判断する | [主張チェックリスト](references/evidence-checklist.md) |
| 開始・停滞・成果確定時の独立した調査 | [外部知識ワーカー](references/external-knowledge.md)・[文献調査](references/literature.md) |
| 成果ごとの取り込みの子とPR、連絡、終了・再開 | [成果と終了](references/loop.md#成果の確定と連絡) |

導入後の試験運用は人間が対象と予算を指定してから始める。実際に詰まった箇所と根拠を残し、
次回に必要な最小の改善を検討する。

ARIS由来の部品の出典とライセンスは [LICENSE.ARIS.txt](LICENSE.ARIS.txt)。
