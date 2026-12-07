## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T214629Z_7024aca06f49_meiji-v6-3773-current-comparison",
      "name": "meiji-v6-3773-current-comparison",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 504.858,
      "log": "[local path]",
      "log_excerpt": "sha256=e7f877c9568edc6dfd27938cc83828cb18bc969291ee79d52faac11208f76a44\nsha256=eab2b7edf59db92be4946966373fcd1c36e20dd7be92adbc7570717fcfec421b\nsha256=23c0a325f915e61495b56c1e7d416d4872b2e118565bf25dac09acdd4280b47e\nsha256=2967690b0d953e5ec0cd4730b0687ecf14a7f29b2757d7a0a76d6551c3be6260\nsha256=506a8ddf93bb4afefc9c810dadcfdccb7d61f6126e632ff78075694bddc4c5b4\nsha256=f7320cfb3bcd796882ae2b00d821f1fcfcbc40e83750c70237cbf7f2761984f0\nauto 3304 statistics cells\nreviewed_sequence 3412 statistics cells\nscenes_sha256=3b99ce4d6f4b44fd3acd32af1538ab641396262e8622e45fdddfca9ebba0a54b\nsha256=069f583e1d8986198c5ab5138b9dcb9152654356021455e21a6d7e4ecf9d53ef\nscenes_sha256=c8924ca9b671ea46ca20882955192a7ab346f827a0e24c72ba9b86d400009dec\nsha256=65b68468ff04c5984c7617f64cc45242d1cbadf58cc02bfb122f9abc8ce0de07"
    }
  ]
}
