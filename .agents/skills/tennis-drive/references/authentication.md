# 専用OAuth接続

Google Cloudの専用project/clientを使い、共有rclone OAuthアプリのquotaに依存しない。
Google Cloud ConsoleでDrive APIを有効化し、OAuth同意画面を設定して
「デスクトップアプリ」のclient JSONをダウンロードする。
作成・初回同意は利用者のアカウントで行い、秘密情報を会話へ貼らせない。
手順の正本は [rclone公式](https://rclone.org/drive/#making-your-own-client-id) と
[Google OAuth](https://developers.google.com/identity/protocols/oauth2/native-app)。

JSONとrclone設定はrepository外に置く。設定を次の場所に作れば、`drive.py` と `colab.py` は指定なしで使う。

```bash
.venv/bin/python .agents/skills/tennis-drive/scripts/configure_oauth.py \
  --client-json /private/path/desktop-client.json \
  --config-output "$HOME/.config/tennis-lab/rclone-drive.conf"
rclone --config "$HOME/.config/tennis-lab/rclone-drive.conf" config reconnect gdrive: --auto-confirm
```

補助scriptは新規のmode 0600設定だけを作り、既存設定を上書きしない。
tokenはまだ無く、`needs_browser_auth`を認証完了と扱わない。
reconnectの出力にはcredentialが含まれ得るため、AIが実行する場合はstdout/stderrを
mode 0600の一時logへ送る。利用者へはlocalhostの認証URLだけを伝え、raw logを表示しない。
接続後は`drive.py quota`と`inspect . --metadata-only`で権限・既存projectのDrive IDを確認する。

Testing状態のExternal OAuthアプリでは、Drive権限を含むrefresh tokenが7日で失効する。
継続運用ではGoogleの案内に従いPublishing statusも設定し、失効を無限retryで隠さない。
[Googleのtoken失効条件](https://developers.google.com/identity/protocols/oauth2#expiration)

## 本番環境へ切り替えた後

Publishing statusを`In production`へ変更したら、同じ専用clientで
[reconnect](https://rclone.org/commands/rclone_config_reconnect/)を行い、再同意してtokenを取得する。
Googleの上記資料はTestingで発行するtokenの期限を定めているが、
本番化だけで既発行tokenの期限も延長されるとは保証していない。

1. 使用中の専用設定をrepository外のmode 0700ディレクトリへmode 0600で保全し、作業用コピーを作る。
2. `rclone --config /private/path/working.conf config reconnect gdrive: --auto-confirm`で作業用コピーを再認証する。
   出力は前述の非公開logへ送り、既存のGoogleアカウントで同意する。既存grantのrevokeは、稼働中sessionも失効させ得るため行わない。
3. client・remote・scopeの維持とrefresh tokenの取得を値を表示せず確認する。
   作業用設定でquota・projectのDrive ID・access tokenのrefreshを検証してから専用設定へ反映する。
   refresh tokenが従来と同じなら、新規発行済みとは報告しない。
4. 設定のmode 0600を確認する。globalのrclone設定は変更しない。

access tokenの`expiry`はrefresh tokenの期限ではない。
接続・refreshの成功を7日超の継続利用を実測した証拠とはせず、本番tokenも失効条件を持つものとして扱う。

## Colabへの反映

Colabも[同じ順序](commands.md#接続設定)で設定を選び、`start` のときにVMへ複製する。
ローカルの設定を更新しても、動いているVMには届かない。`colab.py setup <session>` で送り直す。
認証変更のためにdatasetや成果物のDrive path/IDを変えない。
