旧評価の E006 は2段階とも完了しました。ε=0.12 m では、両モードで E002 の B5 勝者保持を全 seed で維持しました。ε=0.18 m では、seed 44 の保持が B5 0.25% で1点、B5 1% で2点減りました。無介入の M1〜M3 は両設定で同じでした。train の B5 全9条件で、発行した位置範囲は削除前の測定値をすべて含みました（704/704、695/695）。

レビュー後の評価で、子プロセスの計時を再生ラッパーが返すよう修正しました。現 HEAD `ef5fef66ab7c29ace12e2f61006f1cb38c7438e6` で単体テスト230件と pre-commit が通りました。#3494 のレビュー後 baseline から train の採点を抽出し、正式な `compare` に必要な E4 を含む全条件を、2段階の設定で計測中です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T012111Z_b74d78fb3155_e006-review-base","20261205T012111Z_4aee72a2457b_e006-review-wide"]}}