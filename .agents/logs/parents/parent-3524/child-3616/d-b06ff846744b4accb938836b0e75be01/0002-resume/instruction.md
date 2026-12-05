# #3616 親の判断（needs_parent への回答）

- `analytics/hitter_audit.py` を使っていたのは、削除に合意した打者採点の単独CLI（`hitter_eval` の render）だけだった。#3591 で一緒に削除したのが合意どおりで、#3616 の受入条件に「打者監査を残す」と書いたのは親の誤り（#3524 合意記録10 の訂正 https://github.com/Motoki0705/tennis-lab/issues/3524#issuecomment-7438386973）。打者監査は復元しない。受入条件のうち打者監査のテストは対象外として扱い、PR本文にこの理由を書く。
- #3591 は main にマージ済み（main `72da9d5b8408780ef462f10de3ae763b7080d275`）。担当ブランチに最新の main を取り込み（merge）、球補完ショットが消えた状態で光線ショットの削除を仕上げる。
- Blender の共通書き出し・カメラは、Reveal・選手視点が使う分を残す。打者監査が消えて共通部品のどこかが未使用になったら、その部分も消してよい（参照を確かめてから）。
- 検証: 本文の Acceptance checklist（打者監査を除く）、pre-commit、prepush。ready PRを作り（本文は日本語、`Closes #3616`）、PR番号・完全なHEAD・検証結果を報告して `done` を返す。
