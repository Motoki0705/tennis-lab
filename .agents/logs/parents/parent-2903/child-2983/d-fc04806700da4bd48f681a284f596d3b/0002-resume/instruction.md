# #2983: 正式レビューの major 2件を直す

担当親からの続きの指示です。PR #2986（head c74cf8670）の正式レビュー（run parent-2903-84a994cc5f4742d09d69bf2c26d04664）で major が2件出ました。担当親は、2件とも妥当と判断しました。どちらも、旧 hook を実行できる session が移行の判定を通ってしまう、静かな見逃しです。指摘の全文は次のとおりです。

### 同じ旧 hook を実行する設定でも表記が違うと終了0になる

実行検証。旧 worktree で稼働する Claude を模し、旧 hook の `$CLAUDE_PROJECT_DIR` を `${CLAUDE_PROJECT_DIR}` に変えて CLI の `legacy` を呼びました。シェル展開後の Python とスクリプトのパスは同一ですが、元の表記では終了1、波括弧付きでは `hook_command_unverified` と `clean` の終了0になりました。`OLD_HOOK_PREFIX` の文字列一致だけで分類するため、旧 hook を実行できるセッションが手順11を通過します。旧 ops の直接起動と無関係な hook を区別し、同じ実行先になる表記も回帰試験に含めてください。[legacy.py](https://github.com/Motoki0705/tennis-lab/blob/c74cf8670ea663266034b9da80f891901133ece7/.agents/ops/ops_control/legacy.py#L230)

### 再読込未確認の SessionStart が旧コードを実行できても移行判定を通過する

静的な推論。旧コードが残る linked worktree で設定を先に更新し、Claude Code がその変更を適用していない場合、稼働中のセッションは `[local path]` や `[local path]` で保持している旧 `SessionStart` を実行できます。公式仕様には `ConfigChange` が設定の適用を拒否する経路があり、実ホストで確認した `UserPromptSubmit` の2例ではこのケースを判定できません。公開 CLI に擬似セッションを渡す実行検証では、現行設定が `tl` を指すだけで `session_start_reload_unverified` と終了0になりました。現在のメイン checkout の hook が直接起動を終了78で拒否することは別途確認できました。その拒否が実際の起動先でも有効か、稼働中のセッションが新設定へ切り替わったかを確認できる場合に、警告だけで手順12へ進めるようにしてください。[legacy.py](https://github.com/Motoki0705/tennis-lab/blob/c74cf8670ea663266034b9da80f891901133ece7/.agents/ops/ops_control/legacy.py#L260) [Claude Code の設定変更と hook](https://code.claude.com/docs/en/hooks#configchange-decision-control)


## 担当親の方針

1. **hook の分類を、文字列の一致から、実行先の解決に変える。**
   - hook の command を shlex で分ける。展開するのは既知の変数だけにする（`$CLAUDE_PROJECT_DIR` / `${CLAUDE_PROJECT_DIR}` / `$HOME` / `${HOME}` などの、表記の違い）。
   - そのうえで、実行先が旧 ops の入口かどうかを判定する。旧 ops の入口とは、`.agents/ops` の下の Python ファイル、または ops の module を `-m` で起動するもの（cwd や `PYTHONPATH` の指定を含む）である。
   - 解決できない command（未知の変数、shell の構文、`sh -c` など）を、`clean` にしない。旧 ops を指しうるなら失敗にする。ops と無関係なことが確かなものだけを除く。
   - 回帰試験に、同じ実行先になる表記の違いを入れる。
     - 波括弧付きの変数、quote の有無、絶対パス
     - `cd <dir> && python -m board.claude_hook`
     - `env PYTHONPATH=... python -m ...`
2. **`SessionStart` の再読込を確認できない場合は、警告ではなく失敗にする。**
   - 警告に回してよいのは、次のどれかを確かめられた場合だけにする。
     - (a) その session が旧 hook を実行しても拒否される。旧 hook の実行先のファイルが、今は C5 の後のコードで、ファイル指定や直接の起動を終了78で拒否する。たとえば、実行先のファイルに拒否の文があることや、その tree の世代の形を確かめる。メイン checkout の旧 hook は、この場合にあたる。
     - (b) その session が、settings の変更の後に始まった。
     - (c) その session が、新しい設定に切り替わったことを確認できる。
   - 古いコードの linked worktree で設定だけが新しい場合は、(a) を満たさないので失敗にする。
   - (a) の判定の根拠を、出力に残す。たとえば `refused_by_target` などの理由コードにする。
   - `ConfigChange` で設定の適用が拒否されうることにも触れ、なぜその判定で足りるかを README に書く。
3. 初回移行の手順11と ops_control の README を、上の判定に合わせる。

## 進め方
- 修正ごとに回帰試験を付ける。指摘で使われた再現（`${CLAUDE_PROJECT_DIR}` の表記、擬似の session）を試験にする。
- `test_ops_legacy.py`・`test_board_messages.py`・`test_agents_docs.py` と pre-commit を通して push する。
- 実ホストで、`tl --dev <worktree> ops legacy` をもう一度実行し、結果を報告する。メイン checkout の10件の session は、(a) で警告になる見込みである。
- 報告には、完全な HEAD、2件それぞれの対応と証拠（試験名、commit）、実ホストの結果、残る制約を含める。merge-continue は担当親が送る。
- ホストの runtime・systemd・メイン checkout は変えない。
