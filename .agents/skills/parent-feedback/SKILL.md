---
name: parent-feedback
description: 人間の指示で親運用フィードバックの集約Issueを読み、選ばれた項目を出典付きの親Issueにまとめて取り組む。openとclosedの期間を扱う。
---

# 親運用フィードバックに取り組む

1. `tl parent feedback periods` で集約期間とIssue番号を確認する。対象が決まったら `tl parent feedback list --issue M` で読む。openとclosedのどちらも対象にできる。`pending_comment_nonce` または `pending_comment_ids` があれば、項目の選択前に一覧を再取得して反映を確認する。
2. `taken_by` が空の項目を共感数の多い順に示す。各項目のID・要約・共感数・根拠を添え、取り組み済みの項目は取り組み先とともに区別して示す。読み取りの `problems` があれば判断に影響する箇所を伝える。人間に今回取り組む項目を選んでもらう。
3. 選ばれた項目を新しい親Issue **1件** にまとめる。[親Issueの書式と起票手段](../../ops/issues/README.md#cliと整合検査)に従い、`tl issues render` で下書きを整える。各項目の出典として集約IssueのURL、項目のコメントURL、観測・共感した親、実際の根拠を記載する。集約Issueは出典リンクで参照する。
4. 新しい親Issueの担当を[親セッション](../parent-session/SKILL.md)の手順で登録し、`tl parent --parent N feedback take --issue M --items ID[,ID…]` を実値で実行する。履歴を `feedback list --issue M` の `taken_by` で確認し、通常の合意・分割・実装に進む。書き込みの結果が不明なときも同じ親Issueと選択を照合して続ける。

同じ集約Issueを後日また扱うときは、その時点の一覧を読み、人間が選んだ項目をその回の新しい親Issueにまとめる。集約Issueのcloseは周期タイマーが行う。
