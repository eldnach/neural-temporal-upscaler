# Neural Upscaler (URP)

Neural temporal upscaler for Unity, integrated using the SRP upscaler framework (`IUpscaler`).

![Bilinear vs neural upscaling, full view and zoom](Documentation~/images/cat_bilinear_vs_neural.png)

The model extracts latent features from color and depth using a low-res U-Net. The features are upscaled with jitter-aware bilinear sampling and passed through a high-res convolutional layer. The network's reconstruction and the raw jittered samples are accumulated over time.

![Animated cat: native vs STP vs neural](Documentation~/images/cats_native_stp_neural.gif)

This network outputs a temporally stable image, avoiding the ghosting and smearing artifacts common with temporal anti-aliasing upscalers like Unity's STP:

![Cat and lucky cat: native vs STP vs neural](Documentation~/images/cats_native_stp_neural.png)

Shimmering artifacts are also reduced compared to STP:

![Shimmering: native vs STP vs neural](Documentation~/images/shimmer_stp_vs_neural.gif)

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


## Notes

| Topic | Detail |
|---|---|
| Jitter | Full-pixel jitter (±0.5 low-res px, Halton(2,3), 32 phases) comes from `NeuralJitter`. |
| Debug views | `debugView` 1 = raw network output, 2 = warped history, 3 = bilinear upscale of the low-res input. |

