## 親からの追加の文脈（Issue にないもの）

- 基準は main ff825d7d1（統計・Web・照合ツールは 10817b5c8 と同じ）。変更前の出力は、メイン checkout の `.worktree-outputs/p4504-deploy/4504-deploy/main-10817b5c8/{strict,best}[local path]` と `compare-holds.json`。
- 親の分類で分かっていること（確かめてから使う）:
  - サーブ: フォルトの後の番号付けで決まらない試行が 5 本ある。人が「不明」としたのは att30・att37・att56 の 3 本で、上書きしない。att20・att60 は別の理由が残る。att56（frame 0）と att94（frame 25）は映像の頭にあり、前のサーブを否定できない（算出不能に近い）。
  - 打球 778 は、線の判定と人の細目（subtype）が食い違う。
  - 点 36 は、人が挙げた決め手の打球 e042 が、注釈の点の区間（e041 まで）の外にある。
  - 点 7 は、人の確認が A の勝ち、得点の記録が B の勝ち。ボールの判定（S4）は記録の側を支持する。
  - 終わりの出来事を挙げていない点は 14 点。出来事を挙げている 55 点では、最後に採用した出来事と挙げた出来事が全て一致した。
- 検証用の DB は自分で作る。`match-build start-database --container tl4839-<名前> --volume tl4839-<名前> --owner tl4839-<名前>` で作り、返る port と instance を `TENNIS_WEB_DB_*` に入れて `build-match.sh data/tennis_multiview/matches/match_001 --prepare` を実行する。`metrics generate --mode reviewed_sequence --terminal-gt-sources human_reviewed,human_corrected --terminal-gt-min-confidence high` を strict と `--best-estimate` で作る。手順の例はメイン checkout の `.worktree-outputs/p4504-deploy/4504-deploy/verify-main.sh`。終わったら自分の DB だけを消す。`tennis-web-production-*` と `tl4504-*` には接続しない。
- `verify_match` は API を TestClient で動かす。検証用アカウントは自分の DB にだけ作る。`admin approve`・`grant-match`・`media-consent <id> 1 grant` を付けてから、`src.tennis_web.backend.tokens.sign_token` で作ったトークンを `TENNIS_WEB_VERIFY_TOKEN` に入れる。
- 共有の `.venv` に足りないものがあれば、ストレージ層の README の手順で自分の worktree の環境を用意する。メインの `.venv` に `uv sync` しない。
- 本番（tennis-lab.net、本番 DB・API、公開ブランチ `codex/tennis-web-public-policies`）には触れない。main へのマージでは本番は変わらない（#4817）。
- PR 本文は日本語。選手の表示名は書かない（player_01 などの ID を使う）。画面の確認は、実在の人が写らない形（文字・表の抜き出し）で示す。
- 新しい理由・規則の名前を足すなら、画面の日本語の辞書（`src/tennis_web/frontend/src/lib/contract/statistics-ja.json`）にも説明を足す。
