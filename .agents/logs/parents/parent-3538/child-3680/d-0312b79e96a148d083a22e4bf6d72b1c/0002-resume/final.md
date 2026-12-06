#3680 の実装をpushし、`Closes #3680` を付けたready PRを作成しました。 [PR #3683](https://github.com/Motoki0705/tennis-lab/pull/3683)

ブランチは `codex/parent-3538-issue-3680-primary`、HEAD は `797255bc5848094e8235f18261843e45851a2547` です。

4選手をまとめで比較でき、各分析タブでペアと選手を切り替えられます。表示名は所有チームと識別スコープに紐付けてローカルDBで管理し、API経由で表示します。検証にはダミー名を使いました。

V6の同一入力で、選手別セルは公開世代あたり **720件から1,904件（+1,184件）** に増えました。従来の集計値と根拠は一致し、新世代の全3,404セルをAPIと照合しました。指定レシーバーや手動エラー分類の根拠が欠けた個人指標は、算出不可と表示します。

Python 260件、フロント単体173件、Playwright 11件、prepush 289件が通過しました。lint、型検査、API・デモ両ビルド、pre-commitも通過しています。PR CIは起動済みです。検証の詳細は [final.md](https://github.com/Motoki0705/tennis-lab/blob/797255bc5848094e8235f18261843e45851a2547/outputs/final.md) に記録しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}