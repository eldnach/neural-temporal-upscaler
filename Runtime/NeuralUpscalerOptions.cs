#if ENABLE_UPSCALER_FRAMEWORK
using System;
using UnityEngine;
using UnityEngine.Rendering;

namespace NeuralUpscaling.Inference
{
    [Serializable, UnityEngine.Scripting.Preserve]
    public class NeuralUpscalerOptions : UpscalerOptions
    {
        public enum BlendMode { Gaussian, Average }
        [Tooltip("How each frame is blended into the accumulated history.\n" +
                 "Gaussian: the raw jittered samples are weighted by a Gaussian of their distance to the pixel centre, with the network output as fallback. Sharper; recommended.\n" +
                 "Average: the network output is averaged over time per pixel. Slightly steadier, softer.")]
        public BlendMode blendMode = BlendMode.Gaussian;

        [Tooltip("0 = final output. 1 = raw network output (no accumulation). 2 = reprojected history. 3 = bilinear upscale of the low-res input.")]
        [Range(0, 3)] public int debugView = 0;

        [HideInInspector] public ComputeShader compute;
        [HideInInspector] public NeuralUpscaleWeightsAsset weights;
        [HideInInspector] public int hidden = 8;

        public const string DefaultComputePath = "NeuralUpscaler/NeuralUpscale";
        public const string DefaultWeightsPath = "NeuralUpscaler/Models/v1";

        void OnEnable() => EnsureDefaults();
        void OnValidate() => EnsureDefaults();

        public void EnsureDefaults()
        {
            if (compute == null) compute = Resources.Load<ComputeShader>(DefaultComputePath);
            if (weights == null) weights = Resources.Load<NeuralUpscaleWeightsAsset>(DefaultWeightsPath);
        }

        // Fixed internal settings: the values the bundled model is tuned and trained for.
        public enum TaaMode { Off, GlobalAccumulator, PerPixelAccumulator, Splat }
        public TaaMode taaMode => blendMode == BlendMode.Gaussian ? TaaMode.Splat : TaaMode.PerPixelAccumulator;

        public enum GBufferMode { Auto, None, HRGuide, LRLatent }
        public GBufferMode gbufferMode => GBufferMode.Auto;

        public enum MvYFlipMode { Auto, ForceOff, ForceOn }
        public MvYFlipMode mvFlipY => MvYFlipMode.Auto;
        public float mvScale => 1f;

        public bool jitterRenderFlipX => true;
        public bool jitterRenderFlipY => false;
        public float jitterScale => 1f;
        public bool upsampleBilinear => true;

        public enum DebugZeroInput { None, WarpedHistory, ReprojBlur, TemporalDelta }
        public DebugZeroInput debugZeroInput => DebugZeroInput.None;

        public bool spatialSharpenEnabled => false;
        public float spatialSharpenAmount => 2.44f;

        public float historyClampGamma => 2f;
        public float historyClampGammaMoving => 0.75f;
        public float clampMotionPx => 0.25f;
        public float rClampGamma => 0f;
        public float chromaClampGamma => 0.19f;
        public bool historyBicubic => false;

        public float lmax => 2.5f;

        public enum MipBiasMode { Auto, Manual }
        public MipBiasMode mipBiasMode => MipBiasMode.Manual;
        public float mipBias => -1f;

        public float splatSigma => 0.5f;
        public float splatWmax => 32f;
        public float splatRWeight => 0.25f;
        public bool splatLearnedWeight => false;

        public int globalNmax => 64;
        public bool globalOnlyWhenStill => false;

        public int perPixelNmax => 171;
        public float perPixelRejectGamma => 2.62f;
        public float perPixelRejectFloor => 0.03f;

        [HideInInspector] public bool logGpuTiming = false;
        [HideInInspector] public int benchRepeat = 1;
    }
}
#endif
