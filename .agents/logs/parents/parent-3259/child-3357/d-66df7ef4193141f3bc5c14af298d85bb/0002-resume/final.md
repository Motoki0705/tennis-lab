#3357 の ready PR を作成しました。[PR #3372](https://github.com/Motoki0705/tennis-lab/pull/3372)

共有 GPU キューに実行時間の登録・更新、完了履歴への保存、FIFO に沿った開始・終了予定の表示を追加しました。予定を算出できない場合は `unknown` と理由を表示します。

- ブランチ `codex/parent-3259-issue-3357-primary`
- 完全 HEAD `a276798f48ef8f0e683ef4ab90835d22ed9a4ce8`
- 隔離キューと配布版の関連テスト39件、pre-commit、push 前の規約テスト286件が通過しました。規約テストの所要は263.34秒でした。

同じ HEAD で CI の起動を確認しました。実 GPU での計測と稼働中の共有キューへの導入は未実施です。[CI 実行結果](https://github.com/Motoki0705/tennis-lab/actions/runs/47038847302)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}