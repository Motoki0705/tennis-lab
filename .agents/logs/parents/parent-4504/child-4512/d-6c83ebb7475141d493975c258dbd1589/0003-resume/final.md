[PR #4591](https://github.com/Motoki0705/tennis-lab/pull/4591) を ready で作成しました。受入条件3項目を満たし、合成試合の確認画面3枚を掲載しています。

- Web テスト137件、規約テスト275件、フロント単体184件が合格
- ブラウザ44件合格、スマートフォン専用4件は PC でスキップ
- 型検査、lint、ビルド、pre-commit が合格

一覧公開には従来どおり strict 集計が必要です。実試合での確認と本番反映は未実施です。一時 DB は削除済みで、親の追加判断はありません。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4591,"head":"8dbda85e5259e5b93adfbd44619497f5f35e1bf9","verification":[{"status":"passed","summary":"対象HEADでWeb全137件合格（166.07秒）、規約テスト275件合格（301.01秒）、pre-commit合格。push先とPRのHEAD一致を確認"},{"status":"passed","summary":"フロント単体184件、起動6件、型検査、lint、デモ・APIビルド合格。Playwrightは44件合格、スマートフォン専用4件はPCでスキップ。検証後の変更はPythonテストのみ"},{"status":"passed","summary":"合成試合を一時PostgreSQL 17と招待制APIからブラウザで確認。最善推定の既定表示、strictへの切り替え、推定入力の印、strictのみの案内をPRに3画面掲載。一時DB削除済み"}]}