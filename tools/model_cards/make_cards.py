"""Generate the Hugging Face model cards (README.md) of the fujielab-fer models.

Usage:
    python tools/model_cards/make_cards.py [OUT_DIR]      # default OUT_DIR: tools/model_cards/out

writes OUT_DIR/{fujielab-fer-nano,fujielab-fer-atto-192,fujielab-fer-facecodec-n}.md. Upload one with e.g.
    hf upload fujielab/fujielab-fer-nano OUT_DIR/fujielab-fer-nano.md README.md --commit-message "Update model card"
(the output matches the cards on the Hub as of 2026-11-28; edit this script, not the cards, and re-upload).
"""
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "out"
DEMO = "https://huggingface.co/spaces/fujie/fujielab-fer-demo"

def front(tags, base=True, extra_note="", pipeline_tag=None):
    t = "\n".join(f"- {x}" for x in tags)
    b = f"pipeline_tag: {pipeline_tag}\n" if pipeline_tag else ""
    b += "base_model: py-feat/face_multitask_v2\n" if base else ""
    return f"""---
license: other
license_name: research-only-non-commercial
license_link: https://github.com/fujielab/fujielab-fer#licenses-and-model-availability
library_name: pytorch
{b}tags:
{t}
extra_gated_prompt: >-
  This model is derived from py-feat's multitask model (face_multitask_v28, designated by its authors for
  noncommercial research) and from ConvNeXt-V2 ImageNet weights (CC BY-NC 4.0), and was trained on research
  corpora{extra_note}. It is provided for non-commercial research purposes only, on condition that publications
  using it cite the fujielab-fer GitHub repository (https://github.com/fujielab/fujielab-fer) and py-feat.
  Commercial use is not permitted. Requests are reviewed manually.
  本モデルは研究目的に限って提供します（商業利用は不可）。研究成果を発表する際は、fujielab-fer の GitHub リポジトリと py-feat を引用してください。申請は手動で確認します。
extra_gated_fields:
  Name: text
  Affiliation (organization / university): text
  Country: country
  Purpose of use (research topic): text
  I will use this model for non-commercial research purposes only: checkbox
  I will cite the fujielab-fer GitHub repository and py-feat when publishing results obtained with this model: checkbox
  I will not redistribute the model files; others should request access on this page: checkbox
extra_gated_button_content: Request access
---
"""

LICENSE_STUDENT = """## License and terms

- **Non-commercial research use only.** Access is gated; do not redistribute the files.
- This model inherits the terms of its sources:
  - the teacher, py-feat [`face_multitask_v2`](https://huggingface.co/py-feat/face_multitask_v2)
    (`face_multitask_v28`), designated by its authors for noncommercial research. Some of the teacher's training
    datasets restrict models trained on them (e.g. Gaze360, ETH-XGaze, Aff-Wild2); see py-feat's
    [licensing notes](https://github.com/cosanlab/py-feat/tree/main/LICENSES);
  - the ConvNeXt-V2 ImageNet weights used to initialize the backbone ({timm}), CC BY-NC 4.0;
  - the corpora whose images were used for distillation (AffectNet, Hazumi, CMU-MOSEI, MELD, CREMA-D, RAF-DB,
    RAVDESS), most of which are restricted to non-commercial research.
- The teacher's limitations carry over (e.g. AU20 is effectively non-functional; VA is lower than on the teacher's
  model card in our setting). On ExpW the student is lower than the teacher ({expw}); ExpW, DISFA and EmotioNet are
  in the teacher's training data, so scores on them are not held-out.
- Author: Shinya Fujie (Fujie Laboratory, Chiba Institute of Technology; shinya.fujie@chibatech.ac.jp), {date}.
"""

def student(name, use, ja_use, backbone_id, backbone, head, inp, params, rows, agree, mesh, gaze, speed, expw, date, ja_desc):
    tags = ["facial-expression-recognition", "action-units", "valence-arousal", "gaze-estimation", "head-pose",
            "face-mesh", "blendshapes", "knowledge-distillation", "convnextv2", "emotion-recognition", "face",
            "computer-vision", "py-feat"]
    r = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
    s = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in speed)
    return front(tags, pipeline_tag="image-classification") + f"""
# {name}

A facial expression recognition model **distilled** from py-feat's Detectorv2 multitask model (`face_multitask_v28`,
ConvNeXt-V2 tiny) into a light backbone. Intended use: **{use}**. Use it with
[fujielab-fer](https://github.com/fujielab/fujielab-fer) (`pip install fujielab-fer`).

**Online demo:** [try it in your browser]({DEMO}) (Hugging Face Space, webcam; CPU, so results update a few times per second).

{ja_desc}

## Outputs (same as the teacher)

- probabilities of 7 emotions (neutral, happy, sad, surprise, fear, disgust, anger), valence and arousal (-1 to 1)
- presence probabilities of 20 action units (1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 17, 20, 23, 24, 25, 26, 28, 43)
- gaze (yaw, pitch), head pose (6 DoF), a 478-point MediaPipe face mesh and 52 blendshapes

## Usage

After your access request is approved, log in with `hf auth login`.

```python
from fujielab_fer import FaceExpressionRecognizer

fer = FaceExpressionRecognizer(weights="fujielab/{name}")
for f in fer(frame_bgr):
    print(f.emotion_label, f.valence, f.au["AU12"])
```

Demos: `fujielab-fer-demo --weights fujielab/{name}`, `fujielab-fer-web --weights fujielab/{name}`
(`pip install "fujielab-fer[web]"`).

The input is py-feat's crop (face box x1.2 -> square on the long side -> 256x256) resized to {inp}x{inp} (done by the library).

## Model

| Item | Value |
|---|---|
| Backbone | ConvNeXt-V2 {backbone} (`{backbone_id}`, from ImageNet pretraining) |
| Head width (AU, mesh, ...) | {head} |
| Input | {inp}x{inp} |
| Parameters | {params} (teacher 41.7M) |
| Weights | `model.safetensors` (architecture in the metadata `config`, final evaluation in `meta`) |

## Accuracy (compared with the teacher, py-feat v28)

Same face boxes and definitions as our internal benchmark.
UA = mean recall over 7 emotions; AU = mean over 5 AUs (1, 2, 4, 6, 12) (DISFA every 3rd frame).

| Metric | This model | Teacher |
|---|---|---|
{r}

Agreement with the teacher (4,000 held-out faces): emotion argmax {agree}, mesh difference {mesh} px (on the 256 chip),
gaze difference {gaze}.

## Speed (expression model only, one face)

| Environment | This model | Teacher |
|---|---|---|
{s}

## Training

- All teacher outputs distilled without labels (emotion: KL, AU: BCE, gaze: KL over 180 bins, VA / mesh / pose /
  blendshapes: L1 divided by the teacher's standard deviation). Teacher and student see the same augmented input
  (affine, flip, color, blur, low resolution; online, teacher in fp16).
- 668k faces (no labels used): AffectNet train 287k, Hazumi 187k, CMU-MOSEI 78k, MELD 72k, CREMA-D 22k, RAF-DB train
  11k, RAVDESS 10k. The evaluation sets (AffectNet val, RAF-DB test, DISFA, EmotioNet, CK+, JAFFE, AIST, FER2013, ExpW)
  were not used.
- AdamW (lr 1e-3, cosine), batch 128, 400k x 12 epochs, weight EMA. About 3 hours on one RTX 2080 Ti.

""" + LICENSE_STUDENT.format(timm=f"`{backbone_id}`", expw=expw, date=date)

nano = student(
    "fujielab-fer-nano", "with a GPU, accuracy first", "", "convnextv2_nano.fcmae_ft_in22k_in1k", "nano",
    "512 (same as the teacher; initialized from the teacher's head weights)", 224, "28.5M",
    [("RAF-DB test UA", "82.83", "82.48"), ("AffectNet val UA", "60.43", "60.49"),
     ("AffectNet val CCC (V / A)", "0.584 / 0.520", "0.585 / 0.520"), ("DISFA AU F1 / AUC", "70.7 / 96.1", "68.9 / 96.7"),
     ("EmotioNet AU F1 / AUC", "71.8 / 96.0", "71.1 / 96.0")],
    "95.2%", "0.46", "2.68°",
    [("GPU (RTX 4060 Ti, torch.compile + CUDA Graph) B=1", "1.37 ms", "1.93 ms"),
     ("GPU, 8 faces at once (per face)", "0.45 ms", "0.72 ms"), ("CPU (i9-12900K, 4 threads)", "24.6 ms", "38.7 ms")],
    "the atto student: 50.8 vs 57.8", "2026-09-27",
    "py-feat v28 を教師にして軽い ConvNeXt-V2 nano に蒸留した顔表情認識のモデルです（GPU あり・精度優先）。研究目的（非商用）に限って提供します。")
atto = student(
    "fujielab-fer-atto-192", "without a GPU (CPU), speed first", "", "convnextv2_atto.fcmae_ft_in1k", "atto",
    "256 (half of the teacher)", 192, "11.2M",
    [("RAF-DB test UA", "82.09", "82.48"), ("AffectNet val UA", "60.60", "60.49"),
     ("AffectNet val CCC (V / A)", "0.581 / 0.516", "0.585 / 0.520"), ("DISFA AU F1 / AUC", "70.5 / 95.9", "68.9 / 96.7"),
     ("EmotioNet AU F1 / AUC", "71.6 / 96.0", "71.1 / 96.0")],
    "93.4%", "0.54", "2.97°",
    [("GPU (RTX 4060 Ti, torch.compile + CUDA Graph) B=1", "0.76 ms", "1.93 ms"),
     ("GPU, 8 faces at once (per face)", "0.19 ms", "0.72 ms"), ("CPU (i9-12900K, 4 threads)", "8.2 ms", "38.7 ms")],
    "atto with head 512: 50.8 vs 57.8", "2026-09-27",
    "py-feat v28 を教師にして軽い ConvNeXt-V2 atto に蒸留した顔表情認識のモデルです（GPU なし・速度優先）。研究目的（非商用）に限って提供します。")

codec = front(["facial-expression", "tokenizer", "residual-vector-quantization", "spoken-dialogue",
               "voice-activity-projection", "multimodal", "face",
               "facial-expression-recognition", "vap"], base=False,
              extra_note=" (it tokenizes features from fujielab-fer-nano, a distilled student of that model; trained on MHHS, NoXi, Hazumi and Seamless Interaction)") + """
# fujielab-fer-facecodec-n

A causal **tokenizer of facial behavior** (12.5 Hz) to feed multimodal spoken-dialogue models such as VAP (Voice
Activity Projection). Use it through `fujielab_fer.dialogue` of [fujielab-fer](https://github.com/fujielab/fujielab-fer)
(`pip install fujielab-fer`).

**Online demo:** [try it in your browser](""" + DEMO + """) (Hugging Face Space, webcam; check "Tokenizer" to show the encoding and decoding).

音声対話のモデル（マルチモーダルの VAP など）に入れるための、顔の振る舞いの因果的なトークナイザ（12.5 Hz）です。研究目的（非商用）に限って提供します。

## Input and output

- Input: the 25 Hz dialogue features of fujielab-fer (emotion 7, VA 2, AU 20, blendshapes 52, head rotation 3, gaze 2
  = 86 dims; base model **nano**), normalized with statistics balanced across corpora, minus a causal baseline
  (exponential moving average with τ = 60 s). Frames without a face are 0.
- Output: 12.5 Hz tokens (residual vector quantization, 8 x 256, 800 bps; the first codebooks alone also work: 200 bps
  with 2), the quantized latent (128 dims), and features decoded from the tokens (25 Hz, 86 dims).
- Fully causal (only past frames). Real-time processing (`tok.stream()`) gives the same tokens as the offline `encode`.

## Usage

After your access request is approved, log in with `hf auth login`. The base expression model must be
[fujielab-fer-nano](https://huggingface.co/fujielab/fujielab-fer-nano) (request access to it too).

```python
from fujielab_fer import FaceExpressionRecognizer
from fujielab_fer.dialogue import FaceTokenizer, extract_video

fer = FaceExpressionRecognizer(weights="fujielab/fujielab-fer-nano")   # the base model must be nano
tr = extract_video("talk.mp4", fer, model="n")                         # 25 Hz: tr.z [T,86], tr.valid [T]
tok = FaceTokenizer.load("fujielab/fujielab-fer-facecodec-n")
enc = tok.encode(tr.z, tr.valid)                                       # enc.codes [T/2, 8], enc.latent [T/2, 128]
rec = tok.decode(enc.codes[:, :2])                                     # decode from fewer codebooks -> [T, 86]
```

```bash
fujielab-fer-dialogue talk.mp4 -o talk.npz --model n --codec fujielab/fujielab-fer-facecodec-n
```

## Model

| Item | Value |
|---|---|
| Architecture | causal convolution (stride 2) -> causal Transformer (ALiBi) -> RVQ (8 x 256) -> causal decoder |
| Parameters | 8.9M |
| Weights | `model.safetensors` (architecture and the normalization statistics used in training in the metadata `config`), `config.json` |

## Evaluation (speakers not seen in training)

Test data: 313 sessions of MHHS, NoXi, Hazumi and Seamless Interaction, split by speaker.

- Own decoding: correlation between the decoded features and the input (baseline-subtracted), mean over 86 dims
- Linear reconstruction: correlation of a linear reconstruction of the features without baseline subtraction from the latent
- Identity: speaker identification accuracy from the mean and standard deviation over 2 s windows (MHHS 12 speakers,
  chance 8.3%; Seamless 97 speakers, chance 1.0%)

| Features | Own decoding r | Linear reconstruction r | Speaker MHHS % | Speaker Seamless % |
|---|---|---|---|---|
| features as is | – | 0.942 | 90.8 | 88.6 |
| baseline subtracted (τ = 60 s) | – | 0.658 | 16.4 | 13.8 |
| **this model (8 codebooks, 800 bps)** | **0.899** | 0.569 | 42.2 | 12.7 |
| this model (2 codebooks, 200 bps) | 0.839 | 0.520 | 41.1 | 12.8 |

Identity is reduced mainly by the baseline subtraction. Adversarial speaker training (gradient reversal, confusion)
did not reduce leakage on unseen speakers and hurt decoding, so it is not used. MHHS has few speakers and its numbers
are noisy.

## Training

- Data: MHHS (our in-house dialogue corpus), NoXi, Hazumi and Seamless Interaction (2,760 sessions, 205.7 hours).
- Loss: L1 of the decoded features on frames with a face + commitment (0.25). The number of codebooks is drawn from 1-8
  at each step (so that the first codebooks alone can decode). Window 250 frames (10 s), batch 64, AdamW (lr 5e-4),
  60,000 steps.

## License and terms

- **Non-commercial research use only.** Access is gated; do not redistribute the files.
- It inherits the terms of the base expression models (py-feat `face_multitask_v2` and its distilled student
  fujielab-fer-nano, see their cards) and of the training corpora (MHHS, NoXi, Hazumi, Seamless Interaction
  (CC BY-NC 4.0)).
- The base model is nano; features from the teacher (py-feat v28) do not match the normalization statistics.
- Author: Shinya Fujie (Fujie Laboratory, Chiba Institute of Technology; shinya.fujie@chibatech.ac.jp), 2026-10-08.
"""

OUT.mkdir(parents=True, exist_ok=True)
for n, c in [("fujielab-fer-nano", nano), ("fujielab-fer-atto-192", atto), ("fujielab-fer-facecodec-n", codec)]:
    (OUT / f"{n}.md").write_text(c)
