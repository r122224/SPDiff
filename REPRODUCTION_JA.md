# SPDiff の再現手順

SPDiff のみを対象にする。実験の実行は利用者が行う。元の公開設定と、論文の記述に合わせた GC の追加設定を区別して記録する。

## 論文の主な対象

[論文](https://arxiv.org/html/2402.06680) の表2は GC と UCY の MAE、OT、MMD、DTW、衝突数を比較する。図3はフレームごとの OT と MMD、表3と図4はモデルの一部を変更したアブレーションや学習データ量の比較である。別手法を実行せず、SPDiff の結果だけを論文の Ours 行と比較できる。

| データ | 論文 MAE | OT | MMD | DTW | 衝突数 |
|---|---:|---:|---:|---:|---:|
| GC | 0.9116 | 1.3925 | 0.0092 | 0.3332 | 810 |
| UCY | 1.8760 | 4.0564 | 0.0671 | 0.7541 | 372 |

## 既存の結果

- UCY: `experiments/ucy/2026-12-01-00-43-33run/`。Epoch 40 の MAE 1.8771、OT 3.9322、MMD 0.0719、DTW 0.7225、衝突数 654。Epoch 160 は数値が異常に大きい。
- GC: `experiments/gc/2026-12-01-17-59-08run/`。Epoch 198 の MAE 1.1882、OT 2.1276、MMD 0.0202、DTW 0.4419、衝突数 1152。これは元の3区間の学習設定による結果。

これらは評価区間を使って繰り返し測定した結果であり、論文と同じモデル選択手順とは確認できていない。特に UCY の Epoch 40 は評価ログの MAE が小さい時点を事後的に選んだもので、独立したテスト結果とは扱わない。

## UCY の実行

元の `configs/ucy.yaml` は学習162秒、評価54秒。すでに前処理済みデータがある場合、再構築を避けるには設定の `rebuild_dataset` を `False` にする。新しく作り直す場合は `True` にする。実行後は `experiments/ucy/` に新しいフォルダができる。

```bash
conda activate spdiff_env
python main.py --config configs/ucy.yaml
```

## GC の4対1分割による再実験

論文は GC を300秒、学習と評価を4対1と説明する一方、付属の `configs/data_configs/data_finetune_gc.yaml` は学習180秒・評価60秒で、2284〜2344秒の区間を使わない。追加設定 `configs/gc_paper_split.yaml` は、この未使用60秒を学習に追加し、学習240秒・評価60秒にしたもの。これは論文の分割比と時間に合わせた再現候補であり、論文で実際に使った正確な区間であることは未確認。

```bash
conda activate spdiff_env
python main.py --config configs/gc_paper_split.yaml
```

初回は `rebuild_dataset: True` で専用キャッシュ `dataset_built/gc_paper_split_4train_1valid.pkl` を作る。前処理が正常に完了した後は、同設定を `False` にすると再利用できる。既存の3区間用キャッシュとは別ファイル。結果は `experiments/gc_paper_split/` に保存される。

## 結果を見る

各実行フォルダの `.log` に定期評価が記録され、`chpt/` にモデルが保存される。GC は6エポックごと、UCY は10エポックごとに評価する。各評価の `*_p_pred.pth`、`*_labels.pth`、`*_mask_p_pred.pth` は軌跡可視化に使える。例えば：

```bash
python visualize_saved_trajectories.py experiments/ucy/2026-12-01-00-43-33run --epoch 40
```

この画像は1人の軌跡の例であり、論文の定量評価そのものではない。図3に相当する時系列 OT/MMD グラフはこのリポジトリの既定の実行では出力されず、別途実装と検証が必要。表3・図4の全変種も、設定変更だけで論文どおりに実行できると確認できていない。論文の全検証を再現済みとは判断しない。

同じファイル名で複数の評価データを保存するコードなので、評価データを複数に増やした場合、保存される軌跡ファイルは上書きされる。また現在のコードはモデルの重みだけを保存し、optimizer や乱数状態を保存しないため、途中からの厳密な学習再開には対応していない。
