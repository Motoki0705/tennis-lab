Drive配置規約の [PR #3100](https://github.com/Motoki0705/tennis-lab/pull/3100) をreadyで作成しました。HEADは `951291b0f712b970344be665a5deeae8d8a22245`。push前の文書規約テスト111件と、Drive CLIの単体・結合テスト55件が成功しました。

- `clip_037` を承認済みの配置へコピーし、WSLで4映像と `clip.json` のSHA-256を照合しました。期待manifestも公開済みです。
- DINOv3の重複4点は `ckpt/dinov3/` 側とSHA-256が一致し、参照が見つからなかったためゴミ箱へ移しました。空の旧トップ階層も移しました。合成コートのstagingは再現スクリプトから参照されているため保持しました。[コピー・整理の証拠](https://github.com/Motoki0705/tennis-lab/issues/3088#issuecomment-7305543580)

標準資産16点と小規模学習データ2単位は、Driveへの配置とWSLでの照合を実行中です。meiji-iaではPython 3.11とSHA-256照合済みのrcloneを準備済みで、取得検証はWSL側の完了結果を待っています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T082229Z_0fdc86a79427_drive3088-wsl-data","20261201T082431Z_6e30a29907e0_drive3088-wsl-standard"]}}