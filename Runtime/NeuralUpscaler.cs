#if ENABLE_UPSCALER_FRAMEWORK
using System;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.RenderGraphModule;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering.Universal;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace NeuralUpscaling.Inference
{

#if UNITY_EDITOR
    [InitializeOnLoad]
#endif
    [UnityEngine.Scripting.Preserve]
    static class RegisterNeuralUpscaler
    {
#if UNITY_EDITOR
        static RegisterNeuralUpscaler() =>
            UpscalerRegistry.Register<NeuralUpscaler, NeuralUpscalerOptions>(NeuralUpscaler.UPSCALER_ID, NeuralUpscaler.UPSCALER_NAME);
#endif
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        static void Init() =>
            UpscalerRegistry.Register<NeuralUpscaler, NeuralUpscalerOptions>(NeuralUpscaler.UPSCALER_ID, NeuralUpscaler.UPSCALER_NAME);
    }

    [UnityEngine.Scripting.Preserve]
    public class NeuralUpscaler : AbstractUpscaler
    {
        public const string UPSCALER_ID   = "eldnach.neural-upscaler";
        public const string UPSCALER_NAME = "Neural Upscaler (IUpscaler)";

        NeuralUpscalerOptions _options;
        [UnityEngine.Scripting.Preserve] public NeuralUpscaler() { }

        public override string upscalerId => UPSCALER_ID;
        public override string name => UPSCALER_NAME;
        public override bool isTemporal => true;
        public override bool supportsSharpening => false;

        Vector2 _jitter;
        public override void CalculateJitter(int frameIndex, float upscaleRatio, out Vector2 jitter, out bool allowScaling)
        {
            Vector2 j = NeuralUpscaling.NeuralJitter.Offset(frameIndex);
            allowScaling = false;
            j *= Mathf.Clamp01(_options != null ? _options.jitterScale : 1f);

            _jitter = j;
            float sx = (_options != null && _options.jitterRenderFlipX) ? -1f : 1f;
            float sy = (_options != null && _options.jitterRenderFlipY) ? -1f : 1f;
            jitter = new Vector2(j.x * sx, j.y * sy);
        }

        public override float CalculateMipBias(Vector2Int pre, Vector2Int post)
        {
            if (_options != null && _options.mipBiasMode == NeuralUpscalerOptions.MipBiasMode.Manual)
                return _options.mipBias;
            float xB = Mathf.Log((float)pre.x / post.x, 2f);
            float yB = Mathf.Log((float)pre.y / post.y, 2f);
            return Mathf.Min(xB, yB);
        }

        const int HROutputs = 4, ExtraHRInputs = 0;
        int _lrInputs = 4, _guideChannels = 5;
        NeuralUpscalerOptions.GBufferMode _gbufferMode;
        bool _warnLrGbufOnce = true;
        const float JitterSignX = +1f, JitterSignY = -1f;
        const float AlphaMax = 0.98f;
        int _hidden, _hrInputs, _weightCount;
        // Offsets (in floats) of each layer's weights and biases in the flat weight file.
        int _enc0WeightOffset, _enc0BiasOffset, _enc1WeightOffset, _enc1BiasOffset;
        int _bottleneckWeightOffset, _bottleneckBiasOffset;
        int _dec1WeightOffset, _dec1BiasOffset, _dec0WeightOffset, _dec0BiasOffset;
        int _hrWeightOffset, _hrBiasOffset;
        float[] _hrJitterWeightX, _hrJitterWeightY, _hrBias;
        float _sharpenGain;

        int _kernelWarpHistory = -1, _kernelUNetLoad, _kernelUNetConv, _kernelUNetPool, _kernelUNetUpAdd, _kernelHRReference, _kernelSharpen = -1;
        bool _setup;
        bool _warnGbufOnce = true;

        readonly ProfilingSampler _profiler = new ProfilingSampler("NeuralUpscaler");
        double _gpuMsSum; int _gpuMsCount;
        ComputeBuffer _weights;
        ComputeBuffer _hrWeightBuffer;
        ComputeBuffer _hrWeightBufferHalf;
        ComputeBuffer _lrFeatures, _warpedHistory;
        ComputeBuffer _unetInput, _enc0, _down0, _enc1, _down1, _bottleneck, _up1, _dec1, _up0;

        // Fast U-Net path (HID 8, 4 LR inputs): one weight constant buffer per layer.
        const int UNetLayerWeightVectors = 146;
        bool _useFastUNet;
        int _kernelEncodeLR = -1, _kernelConv8, _kernelConv8Pool, _kernelConv8Up;
        ComputeBuffer _enc0Weights, _enc1Weights, _bottleneckWeights, _dec1Weights, _dec0Weights;

        // Kernels from NeuralUpscale.compute: 16×16 HR tiles, HR conv weights in a constant buffer.
        const int HRWeightVectors = 180;
        const int TileSize = 16;
        bool _hasTiledKernels;
        int _kernelHRReferenceGuide = -1;
        // Specialised fused HR kernels (16×16 HR pixels per group, history reprojection included);
        // -1 if the compute shader has none.
        int _kernelHRFast = -1, _kernelHRFastSplat = -1;
        int _kernelHRPoint = -1, _kernelHRPointSplat = -1;   // 1×1 HR conv
        bool _hrIsPointwise;                                  // the model's HR conv is 1×1 (off-centre taps all zero)
        const int FastHRTileWidth = 16, FastHRTileHeight = 16;
        ComputeBuffer _hrWeights;
        RTHandle _historyA, _historyB;
        int _outWidth, _outHeight, _lrWidth, _lrHeight, _frameIndex;
        bool _hasPrevFrame;

        bool Ready => _weights != null && _options != null && _options.compute != null;

        void EnsureSetup()
        {
            if (_setup) return;
            if (_options == null || _options.compute == null || _options.weights == null)
            {
                Debug.LogWarning("[NeuralUpscaler] Assign Compute + Weights on the upscaler options (URP Asset → Quality → Upscaling Filter options).");
                return;
            }
            _kernelWarpHistory      = _options.compute.FindKernel("WarpHistoryHR");
            _kernelUNetLoad  = _options.compute.FindKernel("UNetLoadInput");
            _kernelUNetConv  = _options.compute.FindKernel("UNetConv");
            _kernelUNetPool  = _options.compute.FindKernel("UNetPoolDown");
            _kernelUNetUpAdd = _options.compute.FindKernel("UNetUpAdd");
            _kernelHRReference   = _options.compute.FindKernel("FusedUpsampleHRConvBlend");
            _kernelSharpen   = _options.compute.FindKernel("SharpenPresent");
            bool hasFastKernels = _options.compute.HasKernel("UNetEncodeLR");
            _hasTiledKernels = hasFastKernels;
            if (hasFastKernels)
            {
                _kernelHRReferenceGuide = _options.compute.FindKernel("FusedUpsampleHRConvBlendGuide");
                if (_options.compute.HasKernel("FusedHRFastWarpWide"))
                {
                    _kernelHRFast      = _options.compute.FindKernel("FusedHRFastWarpWide");
                    _kernelHRFastSplat = _options.compute.FindKernel("FusedHRFastSplatWarpWide");
                }
                if (_options.compute.HasKernel("FusedHRPoint"))
                {
                    _kernelHRPoint      = _options.compute.FindKernel("FusedHRPoint");
                    _kernelHRPointSplat = _options.compute.FindKernel("FusedHRPointSplat");
                }
                _kernelEncodeLR   = _options.compute.FindKernel("UNetEncodeLR");
                _kernelConv8      = _options.compute.FindKernel("UNetConv8");
                _kernelConv8Pool  = _options.compute.FindKernel("UNetConv8Pool");
                _kernelConv8Up    = _options.compute.FindKernel("UNetConv8Up");
            }

            _hidden = _options.hidden;
            byte[] bytes = _options.weights.data;
            int n = bytes.Length / 4;
            _gbufferMode = _options.gbufferMode;
            if (_gbufferMode == NeuralUpscalerOptions.GBufferMode.Auto)
            {
                _gbufferMode = NeuralUpscalerOptions.GBufferMode.HRGuide;
                foreach (var m in new[] { NeuralUpscalerOptions.GBufferMode.LRLatent, NeuralUpscalerOptions.GBufferMode.HRGuide, NeuralUpscalerOptions.GBufferMode.None })
                    if (ParamCount(m) == n) { _gbufferMode = m; break; }
            }
            _lrInputs   = (_gbufferMode == NeuralUpscalerOptions.GBufferMode.LRLatent) ? 8 : 4;
            _guideChannels = (_gbufferMode == NeuralUpscalerOptions.GBufferMode.HRGuide)  ? 5 : 0;
            _logSizes = true;
            Debug.Log($"[NeuralUpscaler] G-buffer mode: {_gbufferMode} (_lrInputs {_lrInputs}, HR guide ch {_guideChannels}, weights {n} floats)");
            _hrInputs = _hidden + 3 + 2 + 2 + _guideChannels + ExtraHRInputs;
            int we0 = _hidden*_lrInputs*9, be0 = _hidden, w88 = _hidden*_hidden*9, b8 = _hidden, hw = HROutputs*_hrInputs*9, hb = HROutputs;
            _enc0WeightOffset = 0;            _enc0BiasOffset = _enc0WeightOffset + we0;  _enc1WeightOffset = _enc0BiasOffset + be0;  _enc1BiasOffset = _enc1WeightOffset + w88;
            _bottleneckWeightOffset  = _enc1BiasOffset + b8;   _bottleneckBiasOffset  = _bottleneckWeightOffset  + w88;  _dec1WeightOffset = _bottleneckBiasOffset  + b8;   _dec1BiasOffset = _dec1WeightOffset + w88;
            _dec0WeightOffset = _dec1BiasOffset + b8;   _dec0BiasOffset = _dec0WeightOffset + w88;  _hrWeightOffset  = _dec0BiasOffset + b8;   _hrBiasOffset  = _hrWeightOffset  + hw;
            _weightCount = _hrBiasOffset + hb + 1;

            if (n != _weightCount) Debug.LogWarning($"[NeuralUpscaler] weights {n} floats, expected {_weightCount} — check `hidden` and `gbufferMode` match the trained model.");
            var f = new float[_weightCount];
            Buffer.BlockCopy(bytes, 0, f, 0, Mathf.Min(n, _weightCount) * 4);
            _weights = new ComputeBuffer(_weightCount, sizeof(float));
            _weights.SetData(f);
            _sharpenGain = f[_weightCount - 1];

            _useFastUNet = hasFastKernels && _hidden == 8 && _lrInputs == 4;
            if (_useFastUNet)
            {
                _enc0Weights = LayerWeights(f, _enc0WeightOffset, _lrInputs);
                _enc1Weights = LayerWeights(f, _enc1WeightOffset, _hidden);
                _bottleneckWeights  = LayerWeights(f, _bottleneckWeightOffset,  _hidden);
                _dec1Weights = LayerWeights(f, _dec1WeightOffset, _hidden);
                _dec0Weights = LayerWeights(f, _dec0WeightOffset, _hidden);
            }

            _hrJitterWeightX = new float[HROutputs]; _hrJitterWeightY = new float[HROutputs]; _hrBias = new float[HROutputs];
            int jb = _hidden + 3;
            for (int oc = 0; oc < HROutputs; oc++)
            {
                _hrBias[oc] = f[_hrBiasOffset + oc];
                float sx = 0f, sy = 0f;
                for (int k = 0; k < 9; k++)
                {
                    int ky = k / 3, kx = k % 3;
                    sx += f[_hrWeightOffset + ((oc * _hrInputs + jb)     * 3 + ky) * 3 + kx];
                    sy += f[_hrWeightOffset + ((oc * _hrInputs + jb + 1) * 3 + ky) * 3 + kx];
                }
                _hrJitterWeightX[oc] = sx; _hrJitterWeightY[oc] = sy;
            }

            // A model trained with a 1×1 HR conv stores it as a 3×3 with only the centre tap set.
            _hrIsPointwise = true;
            for (int i = 0; i < HROutputs * _hrInputs * 9 && _hrIsPointwise; i++)
                if (i % 9 != 4 && f[_hrWeightOffset + i] != 0f) _hrIsPointwise = false;

            int hrTaps = _hrInputs * 9;
            int w9 = _hrInputs * 9;
            var hr4  = new Vector4[hrTaps];
            for (int r = 0; r < hrTaps; r++)
            {
                hr4[r]  = new Vector4(f[_hrWeightOffset + r],          f[_hrWeightOffset + r + w9],     f[_hrWeightOffset + r + 2 * w9], f[_hrWeightOffset + r + 3 * w9]);
            }
            _hrWeightBuffer  = new ComputeBuffer(hrTaps, sizeof(float) * 4); _hrWeightBuffer.SetData(hr4);
            var hr16  = new ushort[hrTaps * 4];
            for (int r = 0; r < hrTaps; r++)
            {
                hr16 [r * 4 + 0] = Mathf.FloatToHalf(hr4[r].x);  hr16 [r * 4 + 1] = Mathf.FloatToHalf(hr4[r].y);
                hr16 [r * 4 + 2] = Mathf.FloatToHalf(hr4[r].z);  hr16 [r * 4 + 3] = Mathf.FloatToHalf(hr4[r].w);
            }
            _hrWeightBufferHalf  = new ComputeBuffer(hrTaps, sizeof(ushort) * 4); _hrWeightBufferHalf.SetData(hr16);
            if (_hasTiledKernels)
            {
                var hrPadded = new Vector4[HRWeightVectors];
                Array.Copy(hr4, hrPadded, Mathf.Min(hrTaps, HRWeightVectors));
                _hrWeights = new ComputeBuffer(HRWeightVectors, sizeof(float) * 4, ComputeBufferType.Constant);
                _hrWeights.SetData(hrPadded);
            }
            _setup = true;
        }

        ComputeBuffer LayerWeights(float[] f, int offset, int inC)
        {
            var layer = new float[UNetLayerWeightVectors * 4];
            for (int oc = 0; oc < _hidden; oc++)
                for (int ic = 0; ic < inC; ic++)
                    for (int tap = 0; tap < 9; tap++)
                        layer[(ic * 9 + tap) * _hidden + oc] = f[offset + (oc * inC + ic) * 9 + tap];
            int biases = _hidden * inC * 9;
            Array.Copy(f, offset + biases, layer, biases, _hidden);
            var buffer = new ComputeBuffer(UNetLayerWeightVectors, sizeof(float) * 4, ComputeBufferType.Constant);
            buffer.SetData(layer);
            return buffer;
        }

        void ReleaseLayerWeights()
        {
            _enc0Weights?.Release(); _enc1Weights?.Release(); _bottleneckWeights?.Release(); _dec1Weights?.Release(); _dec0Weights?.Release(); _hrWeights?.Release();
            _enc0Weights = _enc1Weights = _bottleneckWeights = _dec1Weights = _dec0Weights = _hrWeights = null;
        }

        int ParamCount(NeuralUpscalerOptions.GBufferMode m)
        {
            int lrIn = (m == NeuralUpscalerOptions.GBufferMode.LRLatent) ? 8 : 4;
            int hIn  = _hidden + 3 + 2 + 2 + ((m == NeuralUpscalerOptions.GBufferMode.HRGuide) ? 5 : 0) + ExtraHRInputs;
            return _hidden*lrIn*9 + _hidden + 4 * (_hidden*_hidden*9 + _hidden) + HROutputs*hIn*9 + HROutputs + 1;
        }

        void EnsureResolution(int w, int h)
        {
            if (_lrFeatures != null && _outWidth == w && _outHeight == h) return;
            Release();
            _outWidth = w; _outHeight = h; _lrWidth = w / 2; _lrHeight = h / 2;
            int pxHR = w * h, pxLR = _lrWidth * _lrHeight;
            int lrHalfW = _lrWidth / 2, lrHalfH = _lrHeight / 2, lrQuarterW = _lrWidth / 4, lrQuarterH = _lrHeight / 4;
            int pxLR2 = lrHalfW * lrHalfH, pxLR4 = lrQuarterW * lrQuarterH;
            if (!_useFastUNet) _unetInput = new ComputeBuffer(_lrInputs * pxLR,  sizeof(float));
            _enc0  = new ComputeBuffer(_hidden  * pxLR,  sizeof(float));
            _down0  = new ComputeBuffer(_hidden  * pxLR2, sizeof(float));
            _enc1  = new ComputeBuffer(_hidden  * pxLR2, sizeof(float));
            _down1  = new ComputeBuffer(_hidden  * pxLR4, sizeof(float));
            _bottleneck  = new ComputeBuffer(_hidden  * pxLR4, sizeof(float));
            if (!_useFastUNet) _up1 = new ComputeBuffer(_hidden  * pxLR2, sizeof(float));
            _dec1 = new ComputeBuffer(_hidden  * pxLR2, sizeof(float));
            if (!_useFastUNet) _up0 = new ComputeBuffer(_hidden  * pxLR,  sizeof(float));
            _lrFeatures    = new ComputeBuffer(_hidden * pxLR, sizeof(float));
            _warpedHistory  = new ComputeBuffer(5    * pxHR, sizeof(float));
            _historyA = RTHandles.Alloc(w, h, colorFormat: GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite: true,
                                     filterMode: FilterMode.Bilinear, wrapMode: TextureWrapMode.Clamp, name: "NU_HistA");
            _historyB = RTHandles.Alloc(w, h, colorFormat: GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite: true,
                                     filterMode: FilterMode.Bilinear, wrapMode: TextureWrapMode.Clamp, name: "NU_HistB");
            _hasPrevFrame = false; _frameIndex = 0;
        }

        void Release()
        {
            _unetInput?.Release(); _enc0?.Release(); _down0?.Release(); _enc1?.Release(); _down1?.Release();
            _bottleneck?.Release(); _up1?.Release(); _dec1?.Release(); _up0?.Release();
            _unetInput = _enc0 = _down0 = _enc1 = _down1 = _bottleneck = _up1 = _dec1 = _up0 = null;
            _lrFeatures?.Release(); _warpedHistory?.Release(); _lrFeatures = _warpedHistory = null;
            _historyA?.Release(); _historyB?.Release(); _historyA = _historyB = null;
        }

        class PassData { public NeuralUpscaler self; public TextureHandle lr, depth, motion, read, write, output, gb0, gb2; public bool hasMotion, hasDepth, hasHistory, mvFlipY, hasLrGbuf; public Vector4 zbuf; }

        Matrix4x4 _prevView; bool _haveView; int _heldFrames; float _globalBlendAlpha; int _taaModeInt;

        static bool ApproxEqualView(Matrix4x4 a, Matrix4x4 b)
        {
            float s = 0f;
            for (int i = 0; i < 16; i++) s += Mathf.Abs(a[i] - b[i]);
            return s < 1e-5f;
        }

        public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
        {
            UpscalingIO io = frameData.Get<UpscalingIO>();
            var opts = io.options as NeuralUpscalerOptions;
            if (opts != null) opts.EnsureDefaults();
            if (opts != _options || (opts != null && (opts.weights != _weightsRef || opts.gbufferMode != _gbufferModeRef || opts.hidden != _hiddenRef)))
            {
                if (opts != null) { _weightsRef = opts.weights; _gbufferModeRef = opts.gbufferMode; _hiddenRef = opts.hidden; }
                _options = opts; _setup = false;
                _weights?.Release(); _hrWeightBuffer?.Release(); _hrWeightBufferHalf?.Release();
                ReleaseLayerWeights();
                _weights = _hrWeightBuffer = _hrWeightBufferHalf = null;
                Release(); _outWidth = _outHeight = 0;
            }
            EnsureSetup();
            if (!Ready) return;
            if (!io.cameraColor.IsValid()) return;

            _ioDescription = $"io pre={io.preUpscaleResolution} maxPre={io.maxPreUpscaleResolution} post={io.postUpscaleResolution}";
            int postW = io.postUpscaleResolution.x, postH = io.postUpscaleResolution.y;
            if (postW <= 0 || postH <= 0) return;
            EnsureResolution(postW, postH);

            _profiler.enableRecording = _options.logGpuTiming;
            if (_options.logGpuTiming)
            {
                float ms = _profiler.gpuElapsedTime;
                if (ms > 0f) { _gpuMsSum += ms; _gpuMsCount++; }
                if (_gpuMsCount >= 60)
                {
                    Debug.Log($"[NeuralUpscaler] GPU pass {_gpuMsSum / _gpuMsCount:F3} ms avg / {_gpuMsCount} frames  @ {postW}×{postH} (LR {postW/2}×{postH/2})");
                    _gpuMsSum = 0; _gpuMsCount = 0;
                }
            }

            TextureDesc outDesc = io.cameraColor.GetDescriptor(renderGraph);
            outDesc.width = postW; outDesc.height = postH;
            outDesc.format = GraphicsFormatUtility.GetLinearFormat(outDesc.format);
            outDesc.enableRandomWrite = true; outDesc.useMipMap = false; outDesc.autoGenerateMips = false;
            outDesc.msaaSamples = MSAASamples.None; outDesc.clearBuffer = false; outDesc.name = "NeuralUpscalerOutput";
            TextureHandle outputColor = renderGraph.CreateTexture(outDesc);

            bool writeA = (_frameIndex & 1) == 0;
            RTHandle writeRT = writeA ? _historyA : _historyB;
            RTHandle readRT  = writeA ? _historyB : _historyA;
            bool hasHistory = _hasPrevFrame && !io.resetHistory;
            _hasPrevFrame = true; _frameIndex++;

            _taaModeInt = (int)_options.taaMode;
            if (_options.taaMode == NeuralUpscalerOptions.TaaMode.GlobalAccumulator)
            {
                Camera cam = Camera.main;
                Matrix4x4 view = cam != null ? cam.worldToCameraMatrix : Matrix4x4.identity;
                bool moved = !_haveView || !hasHistory || !ApproxEqualView(view, _prevView);
                _heldFrames = moved ? 0 : Mathf.Min(_heldFrames + 1, Mathf.Max(1, _options.globalNmax));
                _prevView = view; _haveView = true;
                _globalBlendAlpha = (float)_heldFrames / (_heldFrames + 1);
                if (_options.globalOnlyWhenStill && moved) _taaModeInt = 0;
            }

            bool mvFlipY = _options.mvFlipY switch
            {
                NeuralUpscalerOptions.MvYFlipMode.ForceOn  => true,
                NeuralUpscalerOptions.MvYFlipMode.ForceOff => false,
                _                                          => io.flippedY,
            };

            using (var b = renderGraph.AddUnsafePass<PassData>("NeuralUpscaler", out var pd, _profiler))
            {
                pd.self = this;
                pd.lr = io.cameraColor;
                pd.depth = io.cameraDepth;
                pd.hasDepth = pd.depth.IsValid();
                pd.zbuf = Shader.GetGlobalVector("_ZBufferParams");
                pd.motion = io.motionVectorColor;
                pd.hasMotion = pd.motion.IsValid();
                pd.read  = renderGraph.ImportTexture(readRT);
                pd.write = renderGraph.ImportTexture(writeRT);
                pd.output = outputColor;
                pd.hasHistory = hasHistory;
                pd.mvFlipY = mvFlipY;
                pd.hasLrGbuf = false;
                if (_gbufferMode == NeuralUpscalerOptions.GBufferMode.LRLatent)
                {
                    TextureHandle[] gb = frameData.Contains<UniversalResourceData>() ? frameData.Get<UniversalResourceData>().gBuffer : null;
                    if (gb != null && gb.Length >= 3 && gb[0].IsValid() && gb[2].IsValid())
                    {
                        pd.gb0 = gb[0]; pd.gb2 = gb[2]; pd.hasLrGbuf = true;
                        b.UseTexture(pd.gb0, AccessFlags.Read);
                        b.UseTexture(pd.gb2, AccessFlags.Read);
                    }
                    else if (_warnLrGbufOnce)
                    {
                        Debug.LogWarning("[NeuralUpscaler] LR-latent model needs the camera's deferred G-buffer — set the renderer to Deferred (AccurateGbufferNormals OFF, as in the capture). Feeding zeros: output will be wrong.");
                        _warnLrGbufOnce = false;
                    }
                }

                b.UseTexture(pd.lr, AccessFlags.Read);
                if (pd.hasDepth) b.UseTexture(pd.depth, AccessFlags.Read);
                if (pd.hasMotion) b.UseTexture(pd.motion, AccessFlags.Read);
                b.UseTexture(pd.read, AccessFlags.Read);
                b.UseTexture(pd.write, AccessFlags.Write);
                b.UseTexture(pd.output, AccessFlags.Write);
                b.AllowPassCulling(false);
                b.AllowGlobalStateModification(true);
                b.SetRenderFunc((PassData d, UnsafeGraphContext ctx) =>
                {
                    var cmd = CommandBufferHelpers.GetNativeCommandBuffer(ctx.cmd);
                    int reps = Mathf.Max(1, d.self._options != null ? d.self._options.benchRepeat : 1);
                    for (int r = 0; r < reps; r++)
                    d.self.Dispatch(cmd,
                        (RTHandle)d.lr, d.hasDepth ? (RTHandle)d.depth : null, d.zbuf,
                        d.hasMotion ? (RTHandle)d.motion : null,
                        (RTHandle)d.read, (RTHandle)d.write, (RTHandle)d.output,
                        d.hasHistory, d.mvFlipY,
                        d.hasLrGbuf ? (RTHandle)d.gb0 : null, d.hasLrGbuf ? (RTHandle)d.gb2 : null);
                });
            }

            io.cameraColor = outputColor;
        }

        NeuralUpscaleWeightsAsset _weightsRef; NeuralUpscalerOptions.GBufferMode _gbufferModeRef; int _hiddenRef;
        bool _logSizes = true;
        string _ioDescription = "";
        static string Describe(RTHandle h)
        {
            if (h == null) return "null";
            if (h.rt != null) return $"{h.rt.width}x{h.rt.height} {h.rt.graphicsFormat} scaled={h.useScaling} ref={h.referenceSize.x}x{h.referenceSize.y} name={h.name}";
            if (h.externalTexture != null) return $"ext {h.externalTexture.width}x{h.externalTexture.height} name={h.name}";
            return "?";
        }

        void Dispatch(CommandBuffer cmd, RTHandle lr, RTHandle depth, Vector4 zbuf, RTHandle motion, RTHandle read, RTHandle write, RTHandle output, bool hasHistory, bool mvFlipY,
                      RTHandle lrGb0, RTHandle lrGb2)
        {
            var cs = _options.compute;
            if (_logSizes)
            {
                _logSizes = false;
                Debug.Log($"[NeuralUpscaler] sizes: {_ioDescription} | lr={_lrWidth}x{_lrHeight} full={_outWidth}x{_outHeight} | color {Describe(lr)} | depth {Describe(depth)} | motion {Describe(motion)} | gb0 {Describe(lrGb0)} | gb2 {Describe(lrGb2)} | zbuf {zbuf} | cam near/far {(Camera.main ? Camera.main.nearClipPlane : -1)}/{(Camera.main ? Camera.main.farClipPlane : -1)}");
            }
            int lrGroupsX = (_lrWidth + 7) / 8, lrGroupsY = (_lrHeight + 7) / 8;
            int hrGroupsX8 = (_outWidth + 7) / 8, hrGroupsY8 = (_outHeight + 7) / 8;
            int hrTile = _hasTiledKernels ? TileSize : 8;
            int hrGroupsX = (_outWidth + hrTile - 1) / hrTile, hrGroupsY = (_outHeight + hrTile - 1) / hrTile;
            bool hrGuideMode = _gbufferMode == NeuralUpscalerOptions.GBufferMode.HRGuide;
            int hrKernel = (_hasTiledKernels && hrGuideMode) ? _kernelHRReferenceGuide : _kernelHRReference;
            bool useFastHR = _kernelHRFast >= 0 && !hrGuideMode && _options.debugView == 0
                       && _options.upsampleBilinear && _options.rClampGamma <= 0f && _options.debugZeroInput == NeuralUpscalerOptions.DebugZeroInput.None
                       && !_options.splatLearnedWeight && !_options.historyBicubic;
            bool splatMode = _taaModeInt == (int)NeuralUpscalerOptions.TaaMode.Splat;
            if (useFastHR) hrKernel = splatMode ? _kernelHRFastSplat : _kernelHRFast;
            if (useFastHR && _hrIsPointwise && _kernelHRPoint >= 0)
                hrKernel = splatMode ? _kernelHRPointSplat : _kernelHRPoint;
            int hrKernelGroupsX = useFastHR ? (_outWidth + FastHRTileWidth - 1) / FastHRTileWidth : hrGroupsX;
            int hrKernelGroupsY = useFastHR ? (_outHeight + FastHRTileHeight - 1) / FastHRTileHeight : hrGroupsY;
            cmd.SetComputeIntParam(cs, "_lrWidth", _lrWidth); cmd.SetComputeIntParam(cs, "_lrHeight", _lrHeight);

            cmd.SetComputeIntParam(cs, "_hasHistory", hasHistory ? 1 : 0);
            cmd.SetComputeIntParam(cs, "_tonemapPresent", 0);
            cmd.SetComputeFloatParam(cs, "_motionScale", _options.mvScale);
            cmd.SetComputeIntParam(cs, "_motionFlipY", mvFlipY ? 1 : 0);
            cmd.SetComputeFloatParam(cs, "_historyClampGamma", _options.historyClampGamma);
            cmd.SetComputeFloatParam(cs, "_historyClampGammaMoving", _options.historyClampGammaMoving);
            cmd.SetComputeFloatParam(cs, "_clampMotionPx", _options.clampMotionPx);
            cmd.SetComputeIntParam(cs, "_upsampleBilinear", _options.upsampleBilinear ? 1 : 0);
            cmd.SetComputeIntParam(cs, "_debugView", _options.debugView);
            cmd.SetComputeIntParam(cs, "_debugZeroInput", (int)_options.debugZeroInput);
            cmd.SetComputeFloatParam(cs, "_alphaMax", AlphaMax);
            cmd.SetComputeFloatParam(cs, "_sharpenGain", _sharpenGain);
            cmd.SetComputeFloatParam(cs, "_rClampGamma", _options.rClampGamma);
            cmd.SetComputeFloatParam(cs, "_chromaClampGamma", _options.chromaClampGamma);
            cmd.SetComputeFloatParam(cs, "_tonemapLmax", _options.lmax);
            cmd.SetComputeIntParam(cs, "_taaMode", _taaModeInt);
            cmd.SetComputeFloatParam(cs, "_splatSigma", _options != null ? _options.splatSigma : 0.5f);
            cmd.SetComputeFloatParam(cs, "_splatMaxWeight", _options != null ? _options.splatWmax : 32f);
            cmd.SetComputeFloatParam(cs, "_splatNetworkWeight", _options != null ? _options.splatRWeight : 0.25f);
            cmd.SetComputeIntParam(cs, "_splatLearned", (_options != null && _options.splatLearnedWeight) ? 1 : 0);
            cmd.SetComputeFloatParam(cs, "_globalBlendAlpha", _globalBlendAlpha);
            cmd.SetComputeFloatParam(cs, "_maxHistoryCount", Mathf.Max(1f, _options.perPixelNmax));
            cmd.SetComputeFloatParam(cs, "_rejectGamma", _options.perPixelRejectGamma);
            cmd.SetComputeFloatParam(cs, "_rejectFloor", _options.perPixelRejectFloor);
            cmd.SetComputeIntParam(cs, "_historyBicubic", _options.historyBicubic ? 1 : 0);
            cmd.SetComputeIntParam(cs, "_historyChannel", _hidden);
            float jitterX = -JitterSignX * _jitter.x, jitterY = -JitterSignY * _jitter.y;
            cmd.SetComputeFloatParam(cs, "_jitterX", jitterX);
            cmd.SetComputeFloatParam(cs, "_jitterY", jitterY);
            cmd.SetComputeIntParam(cs, "_jitterChannel", _hidden + 3);

            int lrHalfW = _lrWidth / 2, lrHalfH = _lrHeight / 2, lrQuarterW = _lrWidth / 4, lrQuarterH = _lrHeight / 4;

            void Conv(ComputeBuffer cin, ComputeBuffer cout, int inC, int outC, int wOff, int bOff, int w, int h)
            {
                SetPassSize(cmd, cs, w, h);
                cmd.SetComputeIntParam(cs, "_inChannels", inC); cmd.SetComputeIntParam(cs, "_outChannels", outC);
                cmd.SetComputeIntParam(cs, "_weightOffset", wOff); cmd.SetComputeIntParam(cs, "_biasOffset", bOff);
                cmd.SetComputeIntParam(cs, "_applyReLU", 1);
                cmd.SetComputeBufferParam(cs, _kernelUNetConv, "_Weights", _weights);
                cmd.SetComputeBufferParam(cs, _kernelUNetConv, "_ConvIn", cin);
                cmd.SetComputeBufferParam(cs, _kernelUNetConv, "_ConvOut", cout);
                cmd.DispatchCompute(cs, _kernelUNetConv, (w + 7) / 8, (h + 7) / 8, 1);
            }
            void Pool(ComputeBuffer pin, ComputeBuffer pout, int inW, int inH, int outW, int outH)
            {
                SetPassSize(cmd, cs, outW, outH);
                cmd.SetComputeIntParam(cs, "_inWidth", inW); cmd.SetComputeIntParam(cs, "_inHeight", inH);
                cmd.SetComputeIntParam(cs, "_poolChannels", _hidden);
                cmd.SetComputeBufferParam(cs, _kernelUNetPool, "_PoolIn", pin);
                cmd.SetComputeBufferParam(cs, _kernelUNetPool, "_ConvOut", pout);
                cmd.DispatchCompute(cs, _kernelUNetPool, (outW + 7) / 8, (outH + 7) / 8, 1);
            }
            void UpAdd(ComputeBuffer uin, ComputeBuffer skip, ComputeBuffer uout, int inW, int inH, int outW, int outH)
            {
                SetPassSize(cmd, cs, outW, outH);
                cmd.SetComputeIntParam(cs, "_inWidth", inW); cmd.SetComputeIntParam(cs, "_inHeight", inH);
                cmd.SetComputeIntParam(cs, "_poolChannels", _hidden);
                cmd.SetComputeBufferParam(cs, _kernelUNetUpAdd, "_ConvIn", uin);
                cmd.SetComputeBufferParam(cs, _kernelUNetUpAdd, "_ConvSkip", skip);
                cmd.SetComputeBufferParam(cs, _kernelUNetUpAdd, "_ConvOut", uout);
                cmd.DispatchCompute(cs, _kernelUNetUpAdd, (outW + 7) / 8, (outH + 7) / 8, 1);
            }

            cmd.SetComputeVectorParam(cs, "_ZBufferParams", zbuf);
            cmd.SetComputeTextureParam(cs, hrKernel, "_LRGBuffer0", lrGb0 != null ? lrGb0 : lr);
            cmd.SetComputeTextureParam(cs, hrKernel, "_LRGBuffer2", lrGb2 != null ? lrGb2 : lr);
            cmd.SetComputeTextureParam(cs, hrKernel, "_Depth", depth != null ? depth : lr);

            if (_useFastUNet)
            {
                void LayerConv(int kernel, ComputeBuffer layerWeights, ComputeBuffer cin, ComputeBuffer skip, ComputeBuffer cout, ComputeBuffer pooled, int w, int h)
                {
                    SetPassSize(cmd, cs, w, h);
                    cmd.SetComputeConstantBufferParam(cs, "UNetConvWeights", layerWeights, 0, layerWeights.count * layerWeights.stride);
                    if (cin    != null) cmd.SetComputeBufferParam(cs, kernel, "_ConvIn", cin);
                    if (skip   != null) cmd.SetComputeBufferParam(cs, kernel, "_ConvSkip", skip);
                    if (pooled != null) cmd.SetComputeBufferParam(cs, kernel, "_PoolOut", pooled);
                    cmd.SetComputeBufferParam(cs, kernel, "_ConvOut", cout);
                    cmd.DispatchCompute(cs, kernel, (w + TileSize - 1) / TileSize, (h + TileSize - 1) / TileSize, 1);
                }
                void SetUpsampleSource(int w, int h)
                {
                    cmd.SetComputeIntParam(cs, "_inWidth", w); cmd.SetComputeIntParam(cs, "_inHeight", h);
                }

                cmd.SetComputeTextureParam(cs, _kernelEncodeLR, "_LRColor", lr);
                cmd.SetComputeTextureParam(cs, _kernelEncodeLR, "_Depth", depth != null ? depth : lr);
                //        kernel            weights             input        skip   output       pooled  size
                LayerConv(_kernelEncodeLR,  _enc0Weights,       null,        null,  _enc0,       _down0, _lrWidth,   _lrHeight);
                LayerConv(_kernelConv8Pool, _enc1Weights,       _down0,      null,  _enc1,       _down1, lrHalfW,    lrHalfH);
                LayerConv(_kernelConv8,     _bottleneckWeights, _down1,      null,  _bottleneck, null,   lrQuarterW, lrQuarterH);
                SetUpsampleSource(lrQuarterW, lrQuarterH);
                LayerConv(_kernelConv8Up,   _dec1Weights,       _bottleneck, _enc1, _dec1,       null,   lrHalfW,    lrHalfH);
                SetUpsampleSource(lrHalfW, lrHalfH);
                LayerConv(_kernelConv8Up,   _dec0Weights,       _dec1,       _enc0, _lrFeatures, null,   _lrWidth,   _lrHeight);
            }
            else
            {
                SetPassSize(cmd, cs, _lrWidth, _lrHeight);
                cmd.SetComputeVectorParam(cs, "_ZBufferParams", zbuf);
                cmd.SetComputeTextureParam(cs, _kernelUNetLoad, "_LRColor", lr);
                cmd.SetComputeTextureParam(cs, _kernelUNetLoad, "_Depth", depth != null ? depth : lr);
                bool lrGbufMode = _gbufferMode == NeuralUpscalerOptions.GBufferMode.LRLatent;
                cmd.SetComputeIntParam(cs, "_useLRGBuffer", lrGbufMode ? 1 : 0);
                cmd.SetComputeIntParam(cs, "_lrGBufferValid", lrGb0 != null && lrGb2 != null ? 1 : 0);
                cmd.SetComputeTextureParam(cs, _kernelUNetLoad, "_LRGBuffer0", lrGb0 != null ? lrGb0 : lr);
                cmd.SetComputeTextureParam(cs, _kernelUNetLoad, "_LRGBuffer2", lrGb2 != null ? lrGb2 : lr);
                cmd.SetComputeVectorParam(cs, "_ZBufferParams", zbuf);
                cmd.SetComputeBufferParam(cs, _kernelUNetLoad, "_ConvOut", _unetInput);
                cmd.DispatchCompute(cs, _kernelUNetLoad, lrGroupsX, lrGroupsY, 1);

                Conv (_unetInput,  _enc0,       _lrInputs, _hidden, _enc0WeightOffset,       _enc0BiasOffset,       _lrWidth,   _lrHeight);
                Pool (_enc0,       _down0,      _lrWidth,   _lrHeight,  lrHalfW,    lrHalfH);
                Conv (_down0,      _enc1,       _hidden,   _hidden, _enc1WeightOffset,       _enc1BiasOffset,       lrHalfW,    lrHalfH);
                Pool (_enc1,       _down1,      lrHalfW,    lrHalfH,    lrQuarterW, lrQuarterH);
                Conv (_down1,      _bottleneck, _hidden,   _hidden, _bottleneckWeightOffset, _bottleneckBiasOffset, lrQuarterW, lrQuarterH);
                UpAdd(_bottleneck, _enc1, _up1, lrQuarterW, lrQuarterH, lrHalfW,    lrHalfH);
                Conv (_up1,        _dec1,       _hidden,   _hidden, _dec1WeightOffset,       _dec1BiasOffset,       lrHalfW,    lrHalfH);
                UpAdd(_dec1,       _enc0, _up0, lrHalfW,    lrHalfH,    _lrWidth,   _lrHeight);
                Conv (_up0,        _lrFeatures, _hidden,   _hidden, _dec0WeightOffset,       _dec0BiasOffset,       _lrWidth,   _lrHeight);
            }

            SetPassSize(cmd, cs, _outWidth, _outHeight);
            cmd.SetComputeIntParam(cs, "_historyChannel", 0);
            cmd.SetComputeTextureParam(cs, _kernelWarpHistory, "_History", read);
            if (motion != null) cmd.SetComputeTextureParam(cs, _kernelWarpHistory, "_Motion", motion);
            cmd.SetComputeTextureParam(cs, _kernelWarpHistory, "_LRColor", lr);
            cmd.SetComputeBufferParam(cs, _kernelWarpHistory, "_WarpedHistoryOut", _warpedHistory);
            if (useFastHR) cmd.SetComputeTextureParam(cs, hrKernel, "_History", read);   // the fused kernel warps the history itself
            else        cmd.DispatchCompute(cs, _kernelWarpHistory, hrGroupsX, hrGroupsY, 1);

            cmd.SetComputeIntParam(cs, "_lrWidth", _lrWidth); cmd.SetComputeIntParam(cs, "_lrHeight", _lrHeight);
            cmd.SetComputeBufferParam(cs, hrKernel, "_Weights", _weights);
            cmd.SetComputeBufferParam(cs, hrKernel, "_WeightsHR", _hrWeightBuffer);
            cmd.SetComputeBufferParam(cs, hrKernel, "_WeightsHRh", _hrWeightBufferHalf);
            cmd.SetComputeBufferParam(cs, hrKernel, "_LRFeatures", _lrFeatures);
            cmd.SetComputeBufferParam(cs, hrKernel, "_WarpedHistory", _warpedHistory);
            cmd.SetComputeTextureParam(cs, hrKernel, "_LRColor", lr);
            if (motion != null) cmd.SetComputeTextureParam(cs, hrKernel, "_Motion", motion);
            cmd.SetComputeIntParam(cs, "_hrGuide", hrGuideMode ? 1 : 0);
            bool haveGbuf = NeuralHRGuide.Normal != null && NeuralHRGuide.Albedo != null && NeuralHRGuide.Depth != null;
            cmd.SetComputeTextureParam(cs, hrKernel, "_HRNormal", haveGbuf ? NeuralHRGuide.Normal : lr);
            cmd.SetComputeTextureParam(cs, hrKernel, "_HRAlbedo", haveGbuf ? NeuralHRGuide.Albedo : lr);
            cmd.SetComputeTextureParam(cs, hrKernel, "_HRDepth",  haveGbuf ? NeuralHRGuide.Depth  : (depth != null ? depth : lr));
            if (hrGuideMode && !haveGbuf && _warnGbufOnce) { Debug.LogWarning("[NeuralUpscaler] HR G-buffer guide textures not available — add the Neural HR Guide renderer feature. Output will be wrong (model trained WITH the guide)."); _warnGbufOnce = false; }
            cmd.SetComputeVectorParam(cs, "_HRBiasWithJitter", new Vector4(
                _hrBias[0] + jitterX * _hrJitterWeightX[0] + jitterY * _hrJitterWeightY[0],
                _hrBias[1] + jitterX * _hrJitterWeightX[1] + jitterY * _hrJitterWeightY[1],
                _hrBias[2] + jitterX * _hrJitterWeightX[2] + jitterY * _hrJitterWeightY[2],
                _hrBias[3] + jitterX * _hrJitterWeightX[3] + jitterY * _hrJitterWeightY[3]));
            cmd.SetComputeTextureParam(cs, hrKernel, "_HistoryOut", write);
            cmd.SetComputeTextureParam(cs, hrKernel, "_PresentTex", output);
            if (_hrWeights != null) cmd.SetComputeConstantBufferParam(cs, "HRConvWeights", _hrWeights, 0, _hrWeights.count * _hrWeights.stride);
            cmd.DispatchCompute(cs, hrKernel, hrKernelGroupsX, hrKernelGroupsY, 1);

            if (_kernelSharpen >= 0 && _options.spatialSharpenEnabled && _options.spatialSharpenAmount > 0f)
            {
                cmd.SetComputeFloatParam(cs, "_sharpenSpatial", _options.spatialSharpenAmount);
                SetPassSize(cmd, cs, _outWidth, _outHeight);
                cmd.SetComputeTextureParam(cs, _kernelSharpen, "_HistoryOut", write);
                cmd.SetComputeTextureParam(cs, _kernelSharpen, "_PresentTex", output);
                cmd.DispatchCompute(cs, _kernelSharpen, hrGroupsX8, hrGroupsY8, 1);
            }
        }

        static void SetPassSize(CommandBuffer cmd, ComputeShader cs, int w, int h)
        {
            cmd.SetComputeIntParam(cs, "_passWidth", w); cmd.SetComputeIntParam(cs, "_passHeight", h);
        }
    }
}
#endif
