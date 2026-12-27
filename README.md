# Neural Upscaler (URP)

Neural temporal upscaler for Unity, integrated through the `IUpscaler` interface. 

![Bilinear vs neural upscaling, full view and zoom](Documentation~/images/cat_bilinear_vs_neural.png)
<p align="center"><em>Bilinear vs Neural (540p upscaled to 1080p)</em></p>

The model extracts latent features from color and depth using a low-res U-Net. The features are upscaled with jitter-aware bilinear sampling and passed through a high-res convolutional layer.

The network's reconstruction and the raw jittered samples are accumulated over time. The model output is a full-res reconstruction of the current frame, helping the accumulator fill the gaps during history resets. This gives a temporally stable image, minimizing the ghosting and smearing artifacts common with temporal upscalers like STP:

![Cat and lucky cat: STP vs neural](Documentation~/images/cats_stp_neural.png)
<p align="center"><em>Temporal stability: Native (1080p) vs STP &amp; Neural (540p → 1080p)</em></p>

![Animated cat: native vs STP vs neural](Documentation~/images/cat_headturn_stp_vs_neural.gif)

![Cat eye close-up during the head turn: STP vs neural](Documentation~/images/cat_headturn_eye_stp_vs_neural_slow.gif)

The temporal accumulator has two blend modes: Average and Gaussian. See [Setup](#setup) for more info. 

## Requirements

| Requirement | Detail |
|---|---|
| Unity | 6000.7 or newer |
| URP | 17.7 or newer |
| Upscaler define | `ENABLE_UPSCALER_FRAMEWORK` is defined automatically by this package's assembly definitions when URP 17.7 or newer is present. |

## Install

Add it from git: **Package Manager → + → Install package from git URL…**, then enter `https://github.com/eldnach/neural-temporal-upscaler.git`.

Or add it to `Packages/manifest.json`:

```json
"com.eldnach.neural-upscaler": "https://github.com/eldnach/neural-temporal-upscaler.git"
```

## Setup

1. On the URP Asset, set **Upscaling Filter** to **Neural Upscaler (IUpscaler)**.
2. Set **Render Scale** to **0.5**. The model is a fixed 2× upscaler.
3. In the upscaler options, pick a **Blend Mode**. Both modes use the same bundled model.

| Blend mode | What it does |
|---|---|
| **Gaussian** (default) | The raw jittered samples are weighted by a Gaussian of their distance to the pixel centre and accumulated at their exact sub-pixel positions. The network output fills in where samples are missing. Sharper; recommended. |
| **Average** | The network output is averaged over time per pixel. Slightly steadier when still, softer. |

For the best image quality and stability it is recommended to re-train the model using your own Unity project.

## Training

The bundled model was pre-trained using a test scene. Re-training it on your own project gives the best image quality and stability.

Start by installing the Neural Training package (`com.unity.ai.training`). Add it to `Packages/manifest.json`:

```json
"com.unity.ai.training": "ssh://git@github.cds.internal.unity3d.com/unity/UnityInferenceEngine.git?path=/NeuralRendering/com.unity.ai.training#damian/neural-upscaler"
```

Open the training window (**Neural Training → Neural Upscaler Trainer**). It walks through four steps: cameras, capture, train and apply.

![Neural Upscaler Trainer window](Documentation~/images/training_window.png)

Assign at least one camera. Make sure each camera uses the same configuration as during gameplay (anti-aliasing, post-processing, renderer, field of view and clip planes). The trainer iterates over the selected cameras and captures a training dataset for each:
- a low-res, jittered color + depth + motion vectors.
- a native 4K target.

The capture saves a large number of EXR images to disk: about 33 MB per frame, so about 12.5 GB per camera for the default 375 frames. Make sure you have enough disk space before training. The capture can be deleted once training is complete.

By default, each camera uses the **Walk And Look** motion: it walks forward, then looks left, right and up, to generate a diverse dataset. Start each camera somewhere representative of gameplay. You can set **Motion** to **Custom** and use your own animation instead. When using Custom, make sure your scripts animate the camera automatically when entering play mode. Use **Disable during capture** for objects that would interfere, such as scripts that load other scenes.

![Cameras and capture](Documentation~/images/training_cameras.png)

When ready:
1. Click **Capture**. The window enters play mode and captures each camera, about 25 minutes per camera for 375 frames at 4K. Each capture appears in the **Datasets** list.
2. Tick the datasets to train on and click **Train**: about 10 minutes for the default 3000 steps on an M4 Pro, faster on a recent NVIDIA GPU. The first run also sets up a Python environment with PyTorch, which takes a few minutes.

While it trains, the window shows the loss graph and a snapshot of the results (output | target | error ×5):

![Training progress and apply](Documentation~/images/training_progress.png)

Once training is complete, click **Apply to URP asset**. The weights are saved as a `.weights` asset named after the scene and assigned to the upscaler options. Follow the steps in [Setup](#setup) to enable the upscaler and inspect the visual output.

## Notes

| Topic | Detail |
|---|---|
| Jitter | Full-pixel jitter (±0.5 low-res px, Halton(2,3), 32 phases) comes from `NeuralJitter`. |
| Debug views | `debugView` 1 = raw network output, 2 = warped history, 3 = bilinear upscale of the low-res input. |

