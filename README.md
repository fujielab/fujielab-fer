# fujielab-fer

顔表情認識のモジュール（総合システムに組み込むライブラリ）とライブデモ。
[fujielab-db の顔表情・AU のベンチマーク](https://github.com/fujielab/fujielab-db/blob/main/benchmark/facial_expression/README.md)
で表情・AU とも上位だった **py-feat Detectorv2（multitask v28）** を軸に、1 回の推論で

- 表情 7 クラス（neutral・happy・sad・surprise・fear・disgust・anger）の確率
- valence・arousal（-1〜1）
- AU 20 個の有無の確率（1・2・4・5・6・7・9・10・11・12・14・15・17・20・23・24・25・26・28・43）
- 視線（pitch・yaw）・頭部姿勢（pitch・roll・yaw）
- 478 点の顔メッシュ（dlib の 68 点も）・MediaPipe の 52 ブレンドシェイプ

を出します。py-feat 本体と同じ数値を保ったまま、**速さを 1 顔 53〜75 ms → 数 ms** にしました（下の「速さ」）。

## 使い方

```bash
~/.local/bin/uv sync                  # .venv を作る（torch・timm・onnxruntime-gpu・opencv ほか）
~/.local/bin/uv sync --extra tensorrt # （任意）顔の検出を TensorRT の fp16 で。初回はエンジンの構築に十数分
uv run fujielab-fer-demo              # カメラ 0 でライブデモ（q で終了）
```

```python
from fujielab_fer import FaceExpressionRecognizer

fer = FaceExpressionRecognizer()              # GPU があれば GPU。初回は重みを取得（HF・insightface）
faces = fer(frame_bgr)                        # list[FaceResult]（OpenCV の BGR の画像）
for f in faces:
    f.emotion_label, f.emotion                # "happy", {"neutral": 0.02, "happy": 0.95, ...}
    f.valence, f.arousal
    f.au["AU12"]                              # AU の有無の確率
    f.gaze, f.head_pose                       # ラジアン（py-feat の Fex と同じ向き）
    f.mesh, f.landmarks68                     # フレームの画素の座標
    f.to_dict()                               # JSON にできる dict（他のモジュールへ送る用）

faces = fer(frame_bgr, boxes=[[x1, y1, x2, y2]])   # 自前の顔の検出の枠を使う（検出を飛ばす）
```

- `FaceExpressionRecognizer(det_size=320)`: カメラの前の大きな顔なら検出の入力を小さくして速く。
- `detect_interval=3`: 検出を 3 フレームに 1 回にし、間のフレームは前のフレームで予測したメッシュから枠を作って追跡する。
- `box_smoothing=0.5, output_smoothing=0.5`: 枠と出力の指数移動平均（ライブでの揺れを抑える。デモの既定）。
- `with_gaze=False, with_blendshapes=False`: 視線・ブレンドシェイプの頭を回さない（少し速い）。
- `compile=False`: torch.compile を使わない（起動は速いが、推論は遅い）。
- 表情のモデルだけを使うときは `MultitaskEngine`（256×256 の uint8 の BGR のチップ → 全出力）。

### デモ

```bash
uv run fujielab-fer-demo --source 0                        # カメラ
uv run fujielab-fer-demo --source in.mp4 --out out.mp4 --no-window --jsonl out.jsonl
uv run fujielab-fer-demo --det-size 320 --detect-interval 3 # さらに速く
uv run fujielab-fer-demo --no-compile                       # 起動を速く（torch.compile なし）
```

キー: `q`/Esc 終了・`m` メッシュ・`a` AU・`s` 平滑化 の切り替え。カメラは別のスレッドで読み続け、常に最新のフレームを
処理する（処理が追いつかなくても遅延が溜まらない）。

### Web UI のデモ（ブラウザのカメラ）

```bash
~/.local/bin/uv sync --extra web               # fastapi・uvicorn（TensorRT も使うなら --extra tensorrt も）
uv run fujielab-fer-web                        # http://localhost:8000
```

- 別の PC のブラウザから使うときは `ssh -L 8000:localhost:8000 silver1` で転送し、手元で `http://localhost:8000` を開く。
  ブラウザはカメラを「安全な接続」（HTTPS か localhost）でしか使わせないため。LAN から直接開くなら
  `uv run fujielab-fer-web --host 0.0.0.0 --ssl`（自己署名の証明書を `~/.cache/fujielab_fer/web/` に作る。初回はブラウザの警告を許可）。
- 仕組み: ブラウザがカメラの映像を自分で表示し、JPEG（長辺 640）を WebSocket で送る → サーバーは結果の JSON（1 顔 4 KB、
  メッシュ込み）だけを返す → ブラウザが映像の上に描く。映像はカメラの fps のまま滑らかで、結果は推論の速さで更新される。
  結果が返るまで次のフレームを送らないので、遅くても遅延が溜まらない。Gradio（や FastRTC）は描いた画像を送り返す作りで、
  遅延と描画の自由度の点でこちらにした。
- 画面: 枠・メッシュ・視線の重ね描き（顔をクリックして選ぶ）、表情の確率、valence・arousal の円環図（直近 3 秒の軌跡）、
  表情の推移（直近 20 秒）、AU 20 個（日本語の説明つき）、頭部姿勢・視線、処理時間。検出の間隔・平滑化・鏡像の切り替え、
  結果の JSONL の保存（「記録」）。
- 接続ごとに追跡の状態を分け（`FaceExpressionRecognizer.session()`）、モデルは 1 つを共有する。
- 速さ（DISFA の動画を 640×480 の JPEG で送る Python のクライアント、TensorRT 640・compile）: 往復 16.5 ms（検出 3 回に 1 回で 9.7 ms）。
  ヘッドレスの Chromium（偽のカメラ）では、ブラウザ側の JPEG の作成も含めて 23 fps・往復 35 ms。

### 速さの計測

```bash
uv run fujielab-fer-bench                          # 表情のモデルだけ（1・2・4・8 顔）
uv run fujielab-fer-bench --source face.jpg        # 検出を含む全体
```

## 構成

```
src/fujielab_fer/
├── _pyfeat_v2.py   py-feat の multitask モデルの、v28 で通る経路だけを取り出した定義（重みのキーは同じ）
├── engine.py       チップ → 全出力の推論器（CUDA Graph・torch.compile・channels_last・出力の転送 1 回）
├── crop.py         py-feat の切り出し（枠 ×1.2 → 長辺の正方形 → 256、反射で埋める）を cv2.warpAffine で
├── detector.py     SCRFD（insightface の buffalo_l の det_10g）を onnxruntime で（TensorRT の fp16 も）
├── recognizer.py   上位の API（検出 → 切り出し → 推論 → フレームの座標、追跡・平滑化）
├── demo.py         ライブデモ（OpenCV のウィンドウ）
├── web/            Web UI のデモ（server.py: FastAPI ＋ WebSocket、static/: index.html・app.js・style.css）
└── bench.py        速さの計測
tests/test_equivalence.py   py-feat 本体との一致（切り出し・推論器・CUDA Graph）
tools/                      py-feat との比較・設定ごとの速さ・検出器の照合・追跡の係数の推定（fujielab-db のベンチマークのキャッシュを使う）
```

## 速さ（何を変えたか）

計測: silver1 の RTX 4060 Ti。**GPU は他のジョブと共有**（使用率 99〜100%、load average 15〜20）で、空いた GPU ならもっと速い。
ベンチマークの「53 ms/顔」も同じ混んだ GPU での値で、今回同じ条件で py-feat を測り直すと 1 顔 75 ms（中央値）だった。

### 表情のモデル（1 顔あたり、`tools/tune_engine.py`・`tools/speed_engine.py`）

| 設定 | 壁時計 B=1 | GPU のカーネル時間 B=1 | 8 顔まとめて（1 顔あたり） |
|---|---|---|---|
| py-feat 本体（ベンチと同じ呼び方: 720p のフレームを GPU へ → 切り出し → 推論） | 75 ms | — | — |
| 自前の定義（同期の除去・AFG の融合・切り出しは cv2・出力の転送 1 回） | 14.2 ms | 7.4 ms | 7.0 ms |
| ＋ CUDA Graph ＋ channels_last | 13.3 ms | 6.4 ms | 6.5 ms |
| ＋ **torch.compile**（既定） | **6.5 ms** | **2.0 ms** | **2.7 ms** |
| （参考）CUDA Graph ＋ channels_last、視線・ブレンドシェイプなし | 6.8 ms | 3.8 ms | 3.0 ms |

効いたもの:

1. **B=1 の推論は GPU の計算（数 ms）より CPU からの起動が重い**。1 回の推論は約 700 個のカーネルからなり、共有の混んだ CPU・GPU では
   起動と同期の待ちが大半を占める。py-feat はさらに 1 回ごとに 2 回、GPU との同期をしていた（目の ROI の添字に Python の list を
   使っているため）→ 添字を buffer にして同期を除き、前処理からモデル・出力のまとめまでを **CUDA Graph** に載せた。
2. **torch.compile**（inductor）: ConvNeXt の LayerNorm・GELU などの細かい演算を融合し、GPU のカーネル時間を 6.4 → 2.0 ms に。
   py-feat のコメントには「compile で AU が 0.16 ずれる」とあるが、v28 では起きない（下の一致の表。初回に 1〜1.5 分、
   2 回目からは inductor のキャッシュで 20 秒ほど）。
3. **切り出しは CPU の cv2.warpAffine で 256×256 だけ**（0.05〜0.15 ms/顔）。py-feat はフレーム全体を GPU へ送って float にし、
   grid_sample で切り出していた。
4. 出力（AU・表情・VA・姿勢・視線・ブレンドシェイプ・メッシュ）を 1 本のテンソルにまとめ、CPU への転送を 11 回 → 1 回に。

### 全体（検出＋切り出し＋表情、DISFA の動画 1024×768・1 顔、`fujielab-fer-bench --source`）

| 構成 | 検出 | 表情 | 合計 |
|---|---|---|---|
| 検出の入力 640（ベンチマークと同じ）、onnxruntime の CUDA | 22.4 ms | 6.1 ms | 29.1 ms（34 fps） |
| 検出の入力 320 | 5.9 ms | 4.9 ms | 11.6 ms（86 fps） |
| 検出の入力 320、3 フレームに 1 回（間はメッシュで追跡） | 平均 2 ms | 6.7 ms | 8.8 ms（113 fps） |
| 検出の入力 640、**TensorRT fp16** | 8.4 ms | 6.2 ms | 15.0 ms（67 fps） |
| 検出の入力 640、TensorRT fp16、3 フレームに 1 回 | 平均 3 ms | 6.6 ms | 7.9 ms（126 fps） |

表情のモデルを速くした結果、**顔の検出（SCRFD、fp32 で 10 GFLOPs）が一番重い部分**になった。検出を軽くする手は:

- **検出の入力を小さく**（`det_size=320`）: カメラの前の対話相手のように顔が大きいときは十分。小さい顔は見落とす。
- **検出を間引いて追跡**（`detect_interval=N`）: 検出しないフレームは、前のフレームで表情のモデルが予測した 478 点のメッシュから
  枠を作る（MediaPipe と同じ考え方）。メッシュの外接矩形 → SCRFD の枠の変換は RAF-DB の 400 顔で推定し（`tools/fit_mesh_to_box.py`）、
  SCRFD の枠との IoU は中央値 0.92、その枠で推論し直したときの表情の確率の差は中央値 0.02。新しく現れた顔は次の検出まで出ない。
- **TensorRT**（`uv sync --extra tensorrt` で入れると `det_backend="auto"` が使う、fp16）: SCRFD 単体で 640 は 20.4 → 6.5 ms、
  320 は 6.9 → 5.3 ms（fp16 の枠の差は最大 0.03 画素）。ただし**初回のエンジンの構築が長い**（混んだ GPU で 640 が約 16 分、
  320 が約 20 分）。できたエンジンは `~/.cache/fujielab_fer/trt/det<size>/` に保存され、2 回目からは数秒で読める
  （onnxruntime はエンジンのファイル名に入力の大きさを入れず、別の大きさで作ると上書きするので、大きさごとにディレクトリを分けた）。
  320 では CUDA EP との差が小さいので、TensorRT が効くのは主に 640。

### まだ試していない高速化

- 表情のモデルの TensorRT 化（ONNX に出す。roi_align も ONNX の RoiAlign に対応）。compile で GPU の時間は 2 ms まで減っているので、
  効果は主に B=1 の CPU 側の手間。
- 検出と表情の推論を別の CUDA ストリーム・スレッドで重ねる（フレーム t の表情と t+1 の検出）。
- 軽い backbone（ConvNeXt-V2 の atto・nano）への蒸留。py-feat の出力を教師にすれば、ラベル無しの顔の動画で学習できる。

## py-feat 本体との一致

`tools/validate_benchmark.py`: fujielab-db のベンチマークの集合を、**ベンチマークと同じ顔の枠**で、このライブラリ（cv2 の切り出し＋
torch.compile ＋ CUDA Graph）で推論し直し、ベンチマークが控えた py-feat 本体の予測と比べた。

| 集合 | 顔の数 | 表情の argmax の一致 | 確率の差（平均） | VA の差 | AU の差 | UA（7 表情）: 本ライブラリ / ベンチ | CCC V・A: 本ライブラリ / ベンチ |
|---|---|---|---|---|---|---|---|
| RAF-DB test | 3,068 | 99.67% | 0.0008 | 0.0016 | 0.0019 | 82.46 / 82.48 | — |
| AffectNet val | 3,999 | 99.60% | 0.0010 | 0.0017 | 0.0017 | 60.46 / 60.49 | 0.584・0.520 / 0.584・0.520 |

差は bf16 の丸めの揺れ（py-feat 自身の bf16 と fp32 の差と同じ大きさ。`tools/tune_engine.py`・`tools/compare_pyfeat.py`）。
AU の確率は最大で 0.09 ほど動く顔があるが、これは AU のグラフ（kNN）の辺が丸めで入れ替わるためで、py-feat の fp32 と bf16 の間でも同じ。
自前の SCRFD はベンチマーク（insightface）の枠と一致（RAF-DB の 100 枚で差の中央値 0 画素、`tools/check_detector.py`）。

## 重み・ライセンス

- **表情のモデル**: HF の [`py-feat/face_multitask_v2`](https://huggingface.co/py-feat/face_multitask_v2) の
  `face_multitask_v28.safetensors`（リビジョン `66c65f28` に固定）。**research-only（非商用）**。
  `FUJIELAB_FER_WEIGHTS` でローカルのファイルを指定できる。
- **顔の検出**: insightface の SCRFD（`buffalo_l/det_10g.onnx`）。`~/.insightface/models/buffalo_l/` に無ければ
  insightface の GitHub のリリースから取得（md5 を確認）。insightface の学習済みモデルは**非商用の研究用**。
- **コード**: `_pyfeat_v2.py` は py-feat 2.1.3（MIT License, © 2022 Jin Hyun Cheong ほか）のモデルの定義を元にしている。

## 注意

- ベンチマーク（fujielab-db）の注意もそのまま当てはまる: py-feat Detectorv2 の学習データの全体の一覧は非公開で、
  ExpW・EmotioNet・DISFA を含むかは不明。VA はモデルカードの値より低い（AffectNet の val の CCC 0.58 / 0.52）。
- AU20 は実質は機能しない（モデルカードの F1 0.057）。
- 速さの数値は共有の GPU（他のジョブと同時）での値。空いた GPU ではさらに速い。
