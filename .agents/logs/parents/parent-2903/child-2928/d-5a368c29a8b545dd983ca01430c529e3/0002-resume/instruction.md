# PR #2940 正式レビュー（1回目）の指摘への対応

正式レビュー（run parent-2903-a796f45befd44866b4c226db41150e13）で、mergeを止める指摘が5件出た。担当親は5件すべてを採用する。

指摘の全文は次のコマンドで読める。
`PYTHONPATH=.agents/ops .venv/bin/python -m parent --parent 2903 merge-status --run-id parent-2903-a796f45befd44866b4c226db41150e13`
（メインcheckoutで実行する。出力の `review.result.major`。）

各指摘には回帰試験を付ける。修正前に失敗し、修正後に通ることを確かめる。

## 1. 補助Launcherが世代lockを取る前に、GCが旧世代を消せる

直接の子プロセスについては、世代の保護を親から子へ途切れずに引き継ぐ。

- 担当親が想定する方式は、Launcherがexecのときに残す世代ディレクトリのFDの番号を、環境変数（例 `TL_RUNTIME_GENERATION_FD`）で公開するものである。
  - Python側の補助プロセスの起動（C3の `child_command()`）は、そのFDを `pass_fds` で子へ渡す。
  - `tl --generation <id>` は、その変数があれば、FDが `<generations>[local path]<id>` と同じディレクトリであること（fstatのdevとino）を確かめ、それを自分の保護として使う。そのうえで、子へ同じ形で引き継ぐ。
- 変数があるのに、FDが無効だったり別のディレクトリを指したりする場合は、終了78と理由コードで失敗する。黙って通常の取得へ戻らない。
- `tl <entry>`（activeの解決）と `--dev` では、受け取った変数を捨てる。必要なら自分のFDで設定し直す。
- systemd-runのような切り離した起動ではFDを渡せない。この場合の扱い（通常の取得、世代がなければ78）をREADMEに書き、試験する。
- Python側の対応（`child_command()` が `pass_fds` を付けること）はC3（PR #2941）とC5の範囲である。このPRでは、Launcher側と、READMEのPython向けの約束だけを実装する。名前と約束は、PR本文とPARENT_RESULTの前の報告に明記する。
- 別の方式がより単純で同じ保証を持つなら、それを選んでよい。その場合は理由を書く。
- 指摘の順序（走査 → 子が `gc.lock` で待つ → 親が終了 → GCが世代lockを取る）を、結合試験で固定する。

## 2. 入口のmoduleが世代の中になくてもexecする

Launcherは、入口の表のmoduleが選んだtreeの検索パス（`<gen>[local path]` と `<gen>`）の中に実体として存在するか、exec前に確かめる。

- 対象は、packageの `__main__.py` か、`.py` のmoduleである。
- ない場合は `entry_missing` で終了78にする。
- Supervisorの `runtime.verify` の起動にも同じ確認を入れる。ない場合は、候補をrejectedにする。
- 試験する場合: 欠落、世代の外（標準ライブラリなど）にある同名のmodule。

## 3. nativeの宣言だけを変えた更新が、同等判定で捨てられる

同等判定に、`generation.json` の有効な宣言（`paths` と `native`）の内容を含める。

- 例: 宣言の正規化したJSONのhashを、tree IDと並べてmanifestに記録して比べる。
- 宣言だけを変える場合を、bare originの試験に加える。

## 4. 停止中に退避した世代が非互換になると、手動で復旧できない

停止中でも、明示的に指定した世代を検査して復旧できる経路を用意する。

- 例: `enable --generation <id>` や、停止中の `pin <id>` で、その世代の検査を行う。
- 退避した世代が非互換のまま、別の互換な世代で復旧する場合を試験する。
- READMEの手動復旧の手順を更新する。

## 5. 台帳の修復や手動GCで、activeの消失が初回起動と同じ扱いになる

一度でも有効化した環境では、activeの消失を、明示的に世代を選ぶまで異常として扱い続ける。

- 例: 初回の有効化をconfigか専用のmarkerに記録し、`repair` と `gc` はそれを消さない。
- `repair`・`gc` を挟んだあとの `update` を試験する。

## 引き渡し

ローカル検証（cargoの3段と関係するpytest）とpre-commitを通し、同じbranchへcommit・pushする。PR本文の検証の節と、受入条件ごとの証拠を新しいHEADで更新する。

報告には次を書く。
- 指摘ごとの対応と、回帰試験の名前。
- 1の方式と、Python側への約束。
- 完全な新しいHEAD。

PR CIの完了を待たずに `state: "done"` を返す。
