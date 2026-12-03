正式レビュー round 1 の3件を修正し、`codex/parent-2750-issue-3136-primary` のHEAD `1cc44d59d37a9d48119284845882887b086831de` をpushしました。検証結果をPR本文に追記し、readyのままCIが起動しました。 [PR #3191](https://github.com/Motoki0705/tennis-lab/pull/3191) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46826354912)

- **可変フレーム間隔** — train 9本・129イベント、test 3本・38イベントで、保存PTS・候補時刻・切り出した窓の時刻が一致しました。実例のframe 213はすべて `15991/4500` 秒でした。窓の9,233フレームでPTSと表示時間を検証し、Meijiの既存1,347窓でも候補との対応とJSON表現を照合しました。
- **評価splitの隔離** — manifestの用途・行・ラベル本文のsplitを照合し、実test 3本のtrain指定をすべて拒否しました。
- **監査画像の照合** — 採用前に画像群のハッシュを検証し、確認動画と結果台帳がある状態でもJPEGの差し替えと欠落を検出しました。

部分版をオフラインで再生成し、ラベル258件、split（train 180・val 41・test 37）、除外776件が公開済みの版とバイト単位で一致しました。manifest SHA-256は前後とも `32480101efbd326691ec73221a6e62342407e72d8f3311c4f72f22529adf55ab` です。 [manifest]([local path])

pre-commit、関連pytest 48件（29.95秒）、push前規約テスト292件（260.44秒）が成功しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}