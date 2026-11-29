# Web server protocol (version 1)

This page describes the protocol of `fujielab-fer-web` (`python -m fujielab_fer.web.server`, module
`src/fujielab_fer/web/server.py`) for clients other than the bundled browser UI. This description is **protocol
version `"1"`**.

The version is bumped on any change that clients must follow: a change in message shape, in key names, or in what a
key means. Adding new keys does not bump the version, so clients should ignore keys they do not know.

## `GET /health`

Use it to check that the server is up before connecting. It does not run the models.

```json
{"ok": true, "service": "fujielab-fer", "version": "0.1.0+195faf8", "package_version": "0.1.0",
 "git": "195faf8", "protocol": "1", "device": "cuda:0", "det_backend": "tensorrt", "det_size": 320, "codec": false}
```

- `version`: the package version. When the server runs from a git checkout of fujielab-fer, it is followed by
  `+<git describe --always --dirty>`, for example `0.1.0+195faf8-dirty`.
- `package_version`: the package version alone.
- `git`: the `git describe` part on its own, or `null` when there is no checkout.
- `protocol`: the version of this protocol, a string. Compare it as a string.
- `codec`: whether the server was started with a face tokenizer (`--codec`).

## WebSocket `/ws`

There is one session per connection. Tracking and smoothing state belong to the connection.

### Server → client: `hello`

The server sends this text message right after the connection is accepted.

```json
{"type": "hello", "service": "fujielab-fer", "version": "0.1.0+195faf8", "package_version": "0.1.0", "git": "195faf8",
 "protocol": "1", "device": "cuda:0", "det_backend": "tensorrt", "det_size": 320,
 "emotions": ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger"],
 "aus": ["AU01", "AU02", "..."], "compile": true, "notice": false, "inflight": 1, "view": "live"}
```

- `emotions` and `aus` give the order of the `emotion` and `au` arrays in the results.
- `codec` is present only when the server has a tokenizer.

### Client → server: a frame (binary)

Each frame is one binary message:

- bytes 0–3: a frame id, uint32, little endian, chosen by the client and echoed back;
- the rest: one JPEG image.

The server processes frames in the order it receives them and answers each one with one `result`, or an `error` if
the JPEG cannot be decoded. Send the next frame after the previous answer arrives, keeping at most N frames in flight,
so that latency does not build up.

### Server → client: `result`

```json
{"type": "result", "id": 17, "w": 640, "h": 480,
 "faces": [{"box": [x1, y1, x2, y2], "score": 0.93, "id": 0, "detected": true,
            "emotion": [7 probabilities], "va": [valence, arousal], "au": [20 probabilities],
            "gaze": [pitch, yaw], "pose": [pitch, roll, yaw], "nose": [x, y], "mesh": [x0, y0, x1, y1, ...]}],
 "timings": {"decode": 1.2, "server": 14.8, "...": 0.0}}
```

- `id`: the frame id from the request.
- `w`, `h`: the size of the decoded JPEG. All coordinates are in pixels of this image (x right, y down). The image is
  not mirrored.
- `faces`: one entry per face. The list is empty when no face is found.
  - `box`: the face box, `[x1, y1, x2, y2]`.
  - `score`: the detector score.
  - `id`: a track id, stable while the face is tracked within the connection.
  - `detected`: `true` when the detector found the face in this frame. `false` means the box was carried over from the
    previous frame's mesh, between detections (`detect_interval` > 1) or when the detector missed the face.
  - `emotion`: probabilities in `hello.emotions` order.
  - `va`: valence and arousal, from -1 to 1.
  - `au`: occurrence probabilities in `hello.aus` order.
  - `gaze`: `[pitch, yaw]` in radians. Pitch is positive upward. Yaw is positive toward the subject's own right, which
    is the image's left.
  - `pose`: head pose `[pitch, roll, yaw]` in radians, with the same orientation as `gaze` (pitch positive up; roll and
    yaw positive toward the subject's right). This is py-feat Fex's orientation.
  - `nose`: the nose tip, `[x, y]`.
  - `mesh`: the 478 MediaPipe points as a flat `[x, y, ...]` list of integer pixels. It is present only while
    `mesh` is on.
- `timings`: per-stage times in milliseconds, for diagnostics only. The keys may change without a version bump.
- `codec`: the tokenizer output. It is present only with `--codec` while the tokenizer is on (see the module
  docstring).

### Server → client: `error`

```json
{"type": "error", "id": 17, "message": "cannot decode JPEG"}
```

### Client → server: `config` and `reset` (text)

```json
{"type": "config", "detect_interval": 1, "smoothing": 0.5, "mesh": true}
{"type": "reset"}
```

All `config` keys are optional:

- `detect_interval`: run face detection every N frames and track in between. The default is 1.
- `smoothing`: smoothing of boxes and outputs, from 0 to 0.9, where 0 means none. The default is 0.5.
- `mesh`: include `mesh` in the results. The default is `true`; turn it off to save bandwidth.
- `codec`, `codec_nq`, `select`: tokenizer controls, used only with `--codec`.

`reset` clears tracking and smoothing.
