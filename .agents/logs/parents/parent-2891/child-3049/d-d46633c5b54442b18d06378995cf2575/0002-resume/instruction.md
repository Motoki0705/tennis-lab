# PR #3060 の正式レビュー（round 1）: major 4件の修正

4件とも採用する。同じPR・同じbranchで修正してpushし、新しい完全HEADと検証結果を報告して `done` を返す。

## 指摘1: pytestの子が稼働中でも制御プロセスの強制終了で枠が空く

実行検証で、xdistと同じexecnetの起動経路を使い、制御プロセスをSIGKILLした直後に、workerが生存したままflockを再取得できました。前景ラッパーは制御プロセスにFDを渡しますが、execnetが起動するworkerには継承されません。detached側もrunnerと直下のコマンドだけにFDを明示的に渡すため、両者が先に消えるとsystemdが残存プロセスを回収する前に次のjobを許可できます。既存E2Eは子を持たない偽pytestをkillするため、この早期解放を検出できません。子の回収まで枠が維持され、その後に待機jobが進むことを検証してください。[前景のFD継承](https://github.com/Motoki0705/tennis-lab/blob/83da029b067269f4802d4f2f18030a09dc1752cd/.agents/ops/lib/local_pytest.py#L152) [detachedのFD継承](https://github.com/Motoki0705/tennis-lab/blob/83da029b067269f4802d4f2f18030a09dc1752cd/.agents/ops/parent/local_jobs.py#L659)

## 指摘2: xdistの実効worker数と予約量が一致しない

PRの計画関数と実際のpytest-xdistの引数解析を実行して確認しました。ラッパーに `-qn8` を渡すと4枠・9 GiBを予約しますが、xdistは8 workerを設定します。逆に10枠・24 GiBの環境で `PYTEST_XDIST_AUTO_NUM_WORKERS=2` を設定して `-n auto` を使うと、xdistは2 workerで動く一方、10枠・21 GiBを予約して他のjobを待たせます。前者はピーク抑制を破り、後者は並行可能なjobを直列化します。実効worker数と起動引数を同じ計画から確定し、既存の引数検査に加えて実xdistの解決結果と予約量を照合してください。[worker数の計画](https://github.com/Motoki0705/tennis-lab/blob/83da029b067269f4802d4f2f18030a09dc1752cd/.agents/ops/lib/local_pytest.py#L25)

## 指摘3: 新しいCLIから旧worktreeのラッパーを起動すると予約した上限が適用されない

計画関数の実行と指定mainの旧ラッパーの静的確認で確認しました。新しい `parent-local-jobs` はラッパー呼び出しの予約量を計算した後、調整済み引数を捨てて元のコマンドを実行します。CPU上限2枠・メモリ上限5 GiBで、`--cwd` に旧worktreeを選んでworker数を省略すると、新しいrunnerは2枠・5 GiBを予約し、旧ラッパーは `-n 4` を付けて起動します。旧worktreeを使う場合にもrunnerが確定したworker上限を実行引数に反映するか、調停できない組み合わせを明示的に拒否してください。既存E2Eは全worktreeに同じ最新版ラッパーをコピーするため、この組み合わせを検出できません。[ラッパー呼び出しの計画](https://github.com/Motoki0705/tennis-lab/blob/83da029b067269f4802d4f2f18030a09dc1752cd/.agents/ops/lib/local_pytest.py#L102) [指定mainのラッパー](https://github.com/Motoki0705/tennis-lab/blob/3a19ce06669d90c2f32b151543cb0fb2f17a8a7f/.agents/ops/pytest_locked.sh#L5)

## 指摘4: 同じ運用ユーザーでもXDG_STATE_HOMEの違いでホスト枠が分裂する

同じUIDで `XDG_STATE_HOME` だけを切り替えてパス解決を実行し、別々の `admission.lock` を選ぶことを確認しました。静的に見ると、各ロックは同じディレクトリ内の予約だけを合算するため、同一ホストで両方が上限までjobを起動できます。既存E2Eは前景とdetachedに同じ `XDG_STATE_HOME` を渡しており、記録先を変えると枠も分かれるケースを検出できません。ホストの調停に使う枠の場所をjobの状態保存先から独立させ、異なる状態設定でも同じ枠で待機することを確認してください。[枠のパス解決と排他](https://github.com/Motoki0705/tennis-lab/blob/83da029b067269f4802d4f2f18030a09dc1752cd/.agents/ops/lib/local_resources.py#L58) [XDG状態ルートの解決](https://github.com/Motoki0705/tennis-lab/blob/83da029b067269f4802d4f2f18030a09dc1752cd/.agents/ops/lib/state_files.py#L35)

## 親の方針
- 指摘1: 予約の寿命を、jobのプロセス群全体（xdistのworkerを含む）の終了まで保つ。
  - 例えば、detachedではsystemdのunitの終了、前景ではプロセスグループの回収を待ってから解放する。
  - 実際に子プロセスを持つpytest（xdist）で、制御プロセスをSIGKILLしても子の回収まで枠が維持されることを、テストで確かめる。
- 指摘2: 実効worker数は、ラッパーが確定して起動引数に明示する。
  - 同じ計画から予約量と引数を作る。
  - xdistの引数の書き方（`-qn8`、`-n auto`、`PYTEST_XDIST_AUTO_NUM_WORKERS` など）を、実際のxdistの解析結果と照合するテストを置く。
  - 解釈できない指定は、明示的に拒否する。
- 指摘3: 調停できない組み合わせは、理由つきで明示的に拒否する。旧worktreeのラッパーとの組み合わせなど。
  - 確定したworker数を実行引数に確実に反映できる場合は、反映でもよい。
  - 静かに上限を外れる経路を残さない。
- 指摘4: ホストの枠の場所は、jobの状態保存先（XDG_STATE_HOME）から独立させ、同じホスト・同じユーザーで1つに定める。例: XDG_RUNTIME_DIR 配下。
  - 前提の場所が使えない場合は、明示的に失敗させる。
  - テスト用に場所を切り替える手段は、専用の明示的な設定だけにする。
