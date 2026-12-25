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
        // Register before anything can create the render pipeline (e.g. a startup quality switch), or URP falls back to another upscaler.
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        static void Init() =>
            UpscalerRegistry.Register<NeuralUpscaler, NeuralUpscalerOptions>(NeuralUpscaler.UPSCALER_ID, NeuralUpscaler.UPSCALER_NAME);
    }

    [UnityEngine.Scripting.Preserve]
    public class NeuralUpscaler : AbstractUpscaler
    {
        public const string UPSCALER_ID   = "eldnach.neural-upscaler";
        public const string UPSCALER_NAME = "Neural Upscaler (IUpscaler)";

        NeuralUpscalerOptions _o;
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
            j *= Mathf.Clamp01(_o != null ? _o.jitterScale : 1f);

            _jitter = j;
            float sx = (_o != null && _o.jitterRenderFlipX) ? -1f : 1f;
            float sy = (_o != null && _o.jitterRenderFlipY) ? -1f : 1f;
            jitter = new Vector2(j.x * sx, j.y * sy);
        }

        public override float CalculateMipBias(Vector2Int pre, Vector2Int post)
        {
            if (_o != null && _o.mipBiasMode == NeuralUpscalerOptions.MipBiasMode.Manual)
                return _o.mipBias;
            float xB = Mathf.Log((float)pre.x / post.x, 2f);
            float yB = Mathf.Log((float)pre.y / post.y, 2f);
            return Mathf.Min(xB, yB);
        }

        const int OUTC = 4, K = 0;
        int LR_IN = 4, GBUF_CH = 5;
        NeuralUpscalerOptions.GBufferMode _gbMode;
        bool _warnLrGbufOnce = true;
        const float JITTER_SX = +1f, JITTER_SY = -1f;
        const float ALPHA_MAX = 0.98f;
        int _HID, _HIN, _wCount;
        int _owE0, _obE0, _owE1, _obE1, _owB, _obB, _owD1, _obD1, _owD0, _obD0, _owH, _obH;
        float[] _jfX, _jfY, _hbias;
        float _sharpenGain;

        int _kWarp = -1, _kUNetLoad, _kUNetConv, _kUNetPool, _kUNetUpAdd, _kFusedHR, _kSharpen = -1;
        bool _setup;
        bool _warnGbufOnce = true;

        readonly ProfilingSampler _prof = new ProfilingSampler("NeuralUpscaler");
        double _gpuMsSum; int _gpuMsCount;
        ComputeBuffer _weights;
        ComputeBuffer _weightsHR;
        ComputeBuffer _weightsHRh;
        ComputeBuffer _L2h, _Hist3;
        ComputeBuffer _uIn0, _uE0, _uD0, _uE1, _uD1, _uBN, _uU1, _uDe1, _uU0;

        // Fast U-Net path (HID 8, 4 LR inputs): one weight constant buffer per layer.
        const int UNetWeightVec4 = 146;
        bool _fastUNet;
        int _kEncodeLR = -1, _kConv8, _kConv8Pool, _kConv8Up;
        ComputeBuffer _cwE0, _cwE1, _cwB, _cwD1, _cwD0;

        // Kernels from NeuralUpscale.compute: 16×16 HR tiles, HR conv weights in a constant buffer.
        const int HRWeightVec4 = 180;
        const int FastTile = 16;
        bool _fastKernels;
        int _kFusedHRGuide = -1;
        ComputeBuffer _cwHR;
        RTHandle _histA, _histB;
        int _fullW, _fullH, _lrW, _lrH, _frame;
        bool _havePrev;

        bool Ready => _weights != null && _o != null && _o.compute != null;

        void EnsureSetup()
        {
            if (_setup) return;
            if (_o == null || _o.compute == null || _o.weights == null)
            {
                Debug.LogWarning("[NeuralUpscaler] Assign Compute + Weights on the upscaler options (URP Asset → Quality → Upscaling Filter options).");
                return;
            }
            _kWarp      = _o.compute.FindKernel("WarpHistoryHR");
            _kUNetLoad  = _o.compute.FindKernel("UNetLoadInput");
            _kUNetConv  = _o.compute.FindKernel("UNetConv");
            _kUNetPool  = _o.compute.FindKernel("UNetPoolDown");
            _kUNetUpAdd = _o.compute.FindKernel("UNetUpAdd");
            _kFusedHR   = _o.compute.FindKernel("FusedUpsampleHRConvBlend");
            _kSharpen   = _o.compute.FindKernel("SharpenPresent");
            bool hasFastKernels = _o.compute.HasKernel("UNetEncodeLR");
            _fastKernels = hasFastKernels;
            if (hasFastKernels)
            {
                _kFusedHRGuide = _o.compute.FindKernel("FusedUpsampleHRConvBlendGuide");
                _kEncodeLR   = _o.compute.FindKernel("UNetEncodeLR");
                _kConv8      = _o.compute.FindKernel("UNetConv8");
                _kConv8Pool  = _o.compute.FindKernel("UNetConv8Pool");
                _kConv8Up    = _o.compute.FindKernel("UNetConv8Up");
            }

            _HID = _o.hidden;
            byte[] bytes = _o.weights.data;
            int n = bytes.Length / 4;
            _gbMode = _o.gbufferMode;
            if (_gbMode == NeuralUpscalerOptions.GBufferMode.Auto)
            {
                _gbMode = NeuralUpscalerOptions.GBufferMode.HRGuide;
                foreach (var m in new[] { NeuralUpscalerOptions.GBufferMode.LRLatent, NeuralUpscalerOptions.GBufferMode.HRGuide, NeuralUpscalerOptions.GBufferMode.None })
                    if (ParamCount(m) == n) { _gbMode = m; break; }
            }
            LR_IN   = (_gbMode == NeuralUpscalerOptions.GBufferMode.LRLatent) ? 8 : 4;
            GBUF_CH = (_gbMode == NeuralUpscalerOptions.GBufferMode.HRGuide)  ? 5 : 0;
            _logSizes = true;
            Debug.Log($"[NeuralUpscaler] G-buffer mode: {_gbMode} (LR_IN {LR_IN}, HR guide ch {GBUF_CH}, weights {n} floats)");
            _HIN = _HID + 3 + 2 + 2 + GBUF_CH + K;
            int we0 = _HID*LR_IN*9, be0 = _HID, w88 = _HID*_HID*9, b8 = _HID, hw = OUTC*_HIN*9, hb = OUTC;
            _owE0 = 0;            _obE0 = _owE0 + we0;  _owE1 = _obE0 + be0;  _obE1 = _owE1 + w88;
            _owB  = _obE1 + b8;   _obB  = _owB  + w88;  _owD1 = _obB  + b8;   _obD1 = _owD1 + w88;
            _owD0 = _obD1 + b8;   _obD0 = _owD0 + w88;  _owH  = _obD0 + b8;   _obH  = _owH  + hw;
            _wCount = _obH + hb + 1;

            if (n != _wCount) Debug.LogWarning($"[NeuralUpscaler] weights {n} floats, expected {_wCount} — check `hidden` and `gbufferMode` match the trained model.");
            var f = new float[_wCount];
            Buffer.BlockCopy(bytes, 0, f, 0, Mathf.Min(n, _wCount) * 4);
            _weights = new ComputeBuffer(_wCount, sizeof(float));
            _weights.SetData(f);
            _sharpenGain = f[_wCount - 1];

            _fastUNet = hasFastKernels && _HID == 8 && LR_IN == 4;
            if (_fastUNet)
            {
                _cwE0 = LayerWeights(f, _owE0, LR_IN);
                _cwE1 = LayerWeights(f, _owE1, _HID);
                _cwB  = LayerWeights(f, _owB,  _HID);
                _cwD1 = LayerWeights(f, _owD1, _HID);
                _cwD0 = LayerWeights(f, _owD0, _HID);
            }

            _jfX = new float[OUTC]; _jfY = new float[OUTC]; _hbias = new float[OUTC];
            int jb = _HID + 3;
            for (int oc = 0; oc < OUTC; oc++)
            {
                _hbias[oc] = f[_obH + oc];
                float sx = 0f, sy = 0f;
                for (int k = 0; k < 9; k++)
                {
                    int ky = k / 3, kx = k % 3;
                    sx += f[_owH + ((oc * _HIN + jb)     * 3 + ky) * 3 + kx];
                    sy += f[_owH + ((oc * _HIN + jb + 1) * 3 + ky) * 3 + kx];
                }
                _jfX[oc] = sx; _jfY[oc] = sy;
            }

            int hrTaps = _HIN * 9;
            int w9 = _HIN * 9;
            var hr4  = new Vector4[hrTaps];
            for (int r = 0; r < hrTaps; r++)
            {
                hr4[r]  = new Vector4(f[_owH + r],          f[_owH + r + w9],     f[_owH + r + 2 * w9], f[_owH + r + 3 * w9]);
            }
            _weightsHR  = new ComputeBuffer(hrTaps, sizeof(float) * 4); _weightsHR.SetData(hr4);
            var hr16  = new ushort[hrTaps * 4];
            for (int r = 0; r < hrTaps; r++)
            {
                hr16 [r * 4 + 0] = Mathf.FloatToHalf(hr4[r].x);  hr16 [r * 4 + 1] = Mathf.FloatToHalf(hr4[r].y);
                hr16 [r * 4 + 2] = Mathf.FloatToHalf(hr4[r].z);  hr16 [r * 4 + 3] = Mathf.FloatToHalf(hr4[r].w);
            }
            _weightsHRh  = new ComputeBuffer(hrTaps, sizeof(ushort) * 4); _weightsHRh.SetData(hr16);
            if (_fastKernels)
            {
                var hrPadded = new Vector4[HRWeightVec4];
                Array.Copy(hr4, hrPadded, Mathf.Min(hrTaps, HRWeightVec4));
                _cwHR = new ComputeBuffer(HRWeightVec4, sizeof(float) * 4, ComputeBufferType.Constant);
                _cwHR.SetData(hrPadded);
            }
            _setup = true;
        }

        // One conv layer for the shader's constant buffer: weights reordered from [outC][inC][tap]
        // to [inC][tap][outC] (so each tap is two float4), then the biases, padded to the buffer size.
        ComputeBuffer LayerWeights(float[] f, int offset, int inC)
        {
            var layer = new float[UNetWeightVec4 * 4];
            for (int oc = 0; oc < _HID; oc++)
                for (int ic = 0; ic < inC; ic++)
                    for (int tap = 0; tap < 9; tap++)
                        layer[(ic * 9 + tap) * _HID + oc] = f[offset + (oc * inC + ic) * 9 + tap];
            int biases = _HID * inC * 9;
            Array.Copy(f, offset + biases, layer, biases, _HID);
            var buffer = new ComputeBuffer(UNetWeightVec4, sizeof(float) * 4, ComputeBufferType.Constant);
            buffer.SetData(layer);
            return buffer;
        }

        void ReleaseLayerWeights()
        {
            _cwE0?.Release(); _cwE1?.Release(); _cwB?.Release(); _cwD1?.Release(); _cwD0?.Release(); _cwHR?.Release();
            _cwE0 = _cwE1 = _cwB = _cwD1 = _cwD0 = _cwHR = null;
        }

        int ParamCount(NeuralUpscalerOptions.GBufferMode m)
        {
            int lrIn = (m == NeuralUpscalerOptions.GBufferMode.LRLatent) ? 8 : 4;
            int hIn  = _HID + 3 + 2 + 2 + ((m == NeuralUpscalerOptions.GBufferMode.HRGuide) ? 5 : 0) + K;
            return _HID*lrIn*9 + _HID + 4 * (_HID*_HID*9 + _HID) + OUTC*hIn*9 + OUTC + 1;
        }

        void EnsureResolution(int w, int h)
        {
            if (_L2h != null && _fullW == w && _fullH == h) return;
            Release();
            _fullW = w; _fullH = h; _lrW = w / 2; _lrH = h / 2;
            int pxHR = w * h, pxLR = _lrW * _lrH;
            int lw2 = _lrW / 2, lh2 = _lrH / 2, lw4 = _lrW / 4, lh4 = _lrH / 4;
            int pxLR2 = lw2 * lh2, pxLR4 = lw4 * lh4;
            if (!_fastUNet) _uIn0 = new ComputeBuffer(LR_IN * pxLR,  sizeof(float));
            _uE0  = new ComputeBuffer(_HID  * pxLR,  sizeof(float));
            _uD0  = new ComputeBuffer(_HID  * pxLR2, sizeof(float));
            _uE1  = new ComputeBuffer(_HID  * pxLR2, sizeof(float));
            _uD1  = new ComputeBuffer(_HID  * pxLR4, sizeof(float));
            _uBN  = new ComputeBuffer(_HID  * pxLR4, sizeof(float));
            if (!_fastUNet) _uU1 = new ComputeBuffer(_HID  * pxLR2, sizeof(float));
            _uDe1 = new ComputeBuffer(_HID  * pxLR2, sizeof(float));
            if (!_fastUNet) _uU0 = new ComputeBuffer(_HID  * pxLR,  sizeof(float));
            _L2h    = new ComputeBuffer(_HID * pxLR, sizeof(float));
            _Hist3  = new ComputeBuffer(5    * pxHR, sizeof(float));
            _histA = RTHandles.Alloc(w, h, colorFormat: GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite: true,
                                     filterMode: FilterMode.Bilinear, wrapMode: TextureWrapMode.Clamp, name: "NU_HistA");
            _histB = RTHandles.Alloc(w, h, colorFormat: GraphicsFormat.R16G16B16A16_SFloat, enableRandomWrite: true,
                                     filterMode: FilterMode.Bilinear, wrapMode: TextureWrapMode.Clamp, name: "NU_HistB");
            _havePrev = false; _frame = 0;
        }

        void Release()
        {
            _uIn0?.Release(); _uE0?.Release(); _uD0?.Release(); _uE1?.Release(); _uD1?.Release();
            _uBN?.Release(); _uU1?.Release(); _uDe1?.Release(); _uU0?.Release();
            _uIn0 = _uE0 = _uD0 = _uE1 = _uD1 = _uBN = _uU1 = _uDe1 = _uU0 = null;
            _L2h?.Release(); _Hist3?.Release(); _L2h = _Hist3 = null;
            _histA?.Release(); _histB?.Release(); _histA = _histB = null;
        }

        class PassData { public NeuralUpscaler self; public TextureHandle lr, depth, motion, read, write, output, gb0, gb2; public bool hasMotion, hasDepth, hasHistory, mvFlipY, hasLrGbuf; public Vector4 zbuf; }

        Matrix4x4 _prevView; bool _haveView; int _heldFrames; float _probeAlpha; int _taaModeInt;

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
            if (opts != _o || (opts != null && (opts.weights != _wRef || opts.gbufferMode != _gbRef || opts.hidden != _hidRef)))
            {
                if (opts != null) { _wRef = opts.weights; _gbRef = opts.gbufferMode; _hidRef = opts.hidden; }
                _o = opts; _setup = false;
                _weights?.Release(); _weightsHR?.Release(); _weightsHRh?.Release();
                ReleaseLayerWeights();
                _weights = _weightsHR = _weightsHRh = null;
                Release(); _fullW = _fullH = 0;
            }
            EnsureSetup();
            if (!Ready) return;
            if (!io.cameraColor.IsValid()) return;

            _ioRes = $"io pre={io.preUpscaleResolution} maxPre={io.maxPreUpscaleResolution} post={io.postUpscaleResolution}";
            int postW = io.postUpscaleResolution.x, postH = io.postUpscaleResolution.y;
            if (postW <= 0 || postH <= 0) return;
            EnsureResolution(postW, postH);

            _prof.enableRecording = _o.logGpuTiming;
            if (_o.logGpuTiming)
            {
                float ms = _prof.gpuElapsedTime;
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

            bool writeA = (_frame & 1) == 0;
            RTHandle writeRT = writeA ? _histA : _histB;
            RTHandle readRT  = writeA ? _histB : _histA;
            bool hasHistory = _havePrev && !io.resetHistory;
            _havePrev = true; _frame++;

            _taaModeInt = (int)_o.taaMode;
            if (_o.taaMode == NeuralUpscalerOptions.TaaMode.GlobalAccumulator)
            {
                Camera cam = Camera.main;
                Matrix4x4 view = cam != null ? cam.worldToCameraMatrix : Matrix4x4.identity;
                bool moved = !_haveView || !hasHistory || !ApproxEqualView(view, _prevView);
                _heldFrames = moved ? 0 : Mathf.Min(_heldFrames + 1, Mathf.Max(1, _o.globalNmax));
                _prevView = view; _haveView = true;
                _probeAlpha = (float)_heldFrames / (_heldFrames + 1);
                if (_o.globalOnlyWhenStill && moved) _taaModeInt = 0;
            }

            bool mvFlipY = _o.mvFlipY switch
            {
                NeuralUpscalerOptions.MvYFlipMode.ForceOn  => true,
                NeuralUpscalerOptions.MvYFlipMode.ForceOff => false,
                _                                          => io.flippedY,
            };

            using (var b = renderGraph.AddUnsafePass<PassData>("NeuralUpscaler", out var pd, _prof))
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
                if (_gbMode == NeuralUpscalerOptions.GBufferMode.LRLatent)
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
                    int reps = Mathf.Max(1, d.self._o != null ? d.self._o.benchRepeat : 1);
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

        NeuralUpscaleWeightsAsset _wRef; NeuralUpscalerOptions.GBufferMode _gbRef; int _hidRef;
        bool _logSizes = true;
        string _ioRes = "";
        static string Sz(RTHandle h)
        {
            if (h == null) return "null";
            if (h.rt != null) return $"{h.rt.width}x{h.rt.height} {h.rt.graphicsFormat} scaled={h.useScaling} ref={h.referenceSize.x}x{h.referenceSize.y} name={h.name}";
            if (h.externalTexture != null) return $"ext {h.externalTexture.width}x{h.externalTexture.height} name={h.name}";
            return "?";
        }

        void Dispatch(CommandBuffer cmd, RTHandle lr, RTHandle depth, Vector4 zbuf, RTHandle motion, RTHandle read, RTHandle write, RTHandle output, bool hasHistory, bool mvFlipY,
                      RTHandle lrGb0, RTHandle lrGb2)
        {
            var cs = _o.compute;
            if (_logSizes)
            {
                _logSizes = false;
                Debug.Log($"[NeuralUpscaler] sizes: {_ioRes} | lr={_lrW}x{_lrH} full={_fullW}x{_fullH} | color {Sz(lr)} | depth {Sz(depth)} | motion {Sz(motion)} | gb0 {Sz(lrGb0)} | gb2 {Sz(lrGb2)} | zbuf {zbuf} | cam near/far {(Camera.main ? Camera.main.nearClipPlane : -1)}/{(Camera.main ? Camera.main.farClipPlane : -1)}");
            }
            int lgx = (_lrW + 7) / 8, lgy = (_lrH + 7) / 8;
            int hgx = (_fullW + 7) / 8, hgy = (_fullH + 7) / 8;
            int hrTile = _fastKernels ? FastTile : 8;
            int tgx = (_fullW + hrTile - 1) / hrTile, tgy = (_fullH + hrTile - 1) / hrTile;
            bool hrGuideMode = _gbMode == NeuralUpscalerOptions.GBufferMode.HRGuide;
            int kHR = (_fastKernels && hrGuideMode) ? _kFusedHRGuide : _kFusedHR;
            cmd.SetComputeIntParam(cs, "_srcW", _lrW); cmd.SetComputeIntParam(cs, "_srcH", _lrH);

            cmd.SetComputeIntParam(cs, "_hasHistory", hasHistory ? 1 : 0);
            cmd.SetComputeIntParam(cs, "_doTonemap", 0);
            cmd.SetComputeFloatParam(cs, "_mvScale", _o.mvScale);
            cmd.SetComputeIntParam(cs, "_mvFlipY", mvFlipY ? 1 : 0);
            cmd.SetComputeFloatParam(cs, "_historyClamp", _o.historyClampGamma);
            cmd.SetComputeFloatParam(cs, "_historyClampMoving", _o.historyClampGammaMoving);
            cmd.SetComputeFloatParam(cs, "_clampMotionPx", _o.clampMotionPx);
            cmd.SetComputeIntParam(cs, "_upsampleBilinear", _o.upsampleBilinear ? 1 : 0);
            cmd.SetComputeIntParam(cs, "_debugView", _o.debugView);
            cmd.SetComputeIntParam(cs, "_dbgZeroInput", (int)_o.debugZeroInput);
            cmd.SetComputeFloatParam(cs, "_alphaMax", ALPHA_MAX);
            cmd.SetComputeFloatParam(cs, "_sharpenGain", _sharpenGain);
            cmd.SetComputeFloatParam(cs, "_rClampGamma", _o.rClampGamma);
            cmd.SetComputeFloatParam(cs, "_chromaClampGamma", _o.chromaClampGamma);
            cmd.SetComputeFloatParam(cs, "_Lmax", _o.lmax);
            cmd.SetComputeIntParam(cs, "_taaMode", _taaModeInt);
            cmd.SetComputeFloatParam(cs, "_splatSigma", _o != null ? _o.splatSigma : 0.5f);
            cmd.SetComputeFloatParam(cs, "_splatWmax", _o != null ? _o.splatWmax : 32f);
            cmd.SetComputeFloatParam(cs, "_splatRWeight", _o != null ? _o.splatRWeight : 0.25f);
            cmd.SetComputeIntParam(cs, "_splatLearned", (_o != null && _o.splatLearnedWeight) ? 1 : 0);
            cmd.SetComputeFloatParam(cs, "_probeAlpha", _probeAlpha);
            cmd.SetComputeFloatParam(cs, "_Nmax", Mathf.Max(1f, _o.perPixelNmax));
            cmd.SetComputeFloatParam(cs, "_rejectGamma", _o.perPixelRejectGamma);
            cmd.SetComputeFloatParam(cs, "_rejectFloor", _o.perPixelRejectFloor);
            cmd.SetComputeIntParam(cs, "_historyBicubic", _o.historyBicubic ? 1 : 0);
            cmd.SetComputeIntParam(cs, "_histBase", _HID);
            float jx = -JITTER_SX * _jitter.x, jy = -JITTER_SY * _jitter.y;
            cmd.SetComputeFloatParam(cs, "_jitX", jx);
            cmd.SetComputeFloatParam(cs, "_jitY", jy);
            cmd.SetComputeIntParam(cs, "_jitBase", _HID + 3);

            int lw2 = _lrW / 2, lh2 = _lrH / 2, lw4 = _lrW / 4, lh4 = _lrH / 4;

            void Conv(ComputeBuffer cin, ComputeBuffer cout, int inC, int outC, int wOff, int bOff, int w, int h)
            {
                SetRes(cmd, cs, w, h);
                cmd.SetComputeIntParam(cs, "_inC", inC); cmd.SetComputeIntParam(cs, "_outC", outC);
                cmd.SetComputeIntParam(cs, "_wOff", wOff); cmd.SetComputeIntParam(cs, "_bOff", bOff);
                cmd.SetComputeIntParam(cs, "_applyReLU", 1);
                cmd.SetComputeBufferParam(cs, _kUNetConv, "_Weights", _weights);
                cmd.SetComputeBufferParam(cs, _kUNetConv, "_CIn", cin);
                cmd.SetComputeBufferParam(cs, _kUNetConv, "_COut", cout);
                cmd.DispatchCompute(cs, _kUNetConv, (w + 7) / 8, (h + 7) / 8, 1);
            }
            void Pool(ComputeBuffer pin, ComputeBuffer pout, int inW, int inH, int outW, int outH)
            {
                SetRes(cmd, cs, outW, outH);
                cmd.SetComputeIntParam(cs, "_inW", inW); cmd.SetComputeIntParam(cs, "_inH", inH);
                cmd.SetComputeIntParam(cs, "_poolC", _HID);
                cmd.SetComputeBufferParam(cs, _kUNetPool, "_PIn", pin);
                cmd.SetComputeBufferParam(cs, _kUNetPool, "_COut", pout);
                cmd.DispatchCompute(cs, _kUNetPool, (outW + 7) / 8, (outH + 7) / 8, 1);
            }
            void UpAdd(ComputeBuffer uin, ComputeBuffer skip, ComputeBuffer uout, int inW, int inH, int outW, int outH)
            {
                SetRes(cmd, cs, outW, outH);
                cmd.SetComputeIntParam(cs, "_inW", inW); cmd.SetComputeIntParam(cs, "_inH", inH);
                cmd.SetComputeIntParam(cs, "_poolC", _HID);
                cmd.SetComputeBufferParam(cs, _kUNetUpAdd, "_CIn", uin);
                cmd.SetComputeBufferParam(cs, _kUNetUpAdd, "_CSkip", skip);
                cmd.SetComputeBufferParam(cs, _kUNetUpAdd, "_COut", uout);
                cmd.DispatchCompute(cs, _kUNetUpAdd, (outW + 7) / 8, (outH + 7) / 8, 1);
            }

            cmd.SetComputeVectorParam(cs, "_ZBufferParams", zbuf);
            cmd.SetComputeTextureParam(cs, kHR, "_LRGBuffer0", lrGb0 != null ? lrGb0 : lr);
            cmd.SetComputeTextureParam(cs, kHR, "_LRGBuffer2", lrGb2 != null ? lrGb2 : lr);
            cmd.SetComputeTextureParam(cs, kHR, "_Depth", depth != null ? depth : lr);

            if (_fastUNet)
            {
                void LayerConv(int kernel, ComputeBuffer layerWeights, ComputeBuffer cin, ComputeBuffer skip, ComputeBuffer cout, ComputeBuffer pooled, int w, int h)
                {
                    SetRes(cmd, cs, w, h);
                    cmd.SetComputeConstantBufferParam(cs, "UNetConvWeights", layerWeights, 0, layerWeights.count * layerWeights.stride);
                    if (cin    != null) cmd.SetComputeBufferParam(cs, kernel, "_CIn", cin);
                    if (skip   != null) cmd.SetComputeBufferParam(cs, kernel, "_CSkip", skip);
                    if (pooled != null) cmd.SetComputeBufferParam(cs, kernel, "_POut", pooled);
                    cmd.SetComputeBufferParam(cs, kernel, "_COut", cout);
                    cmd.DispatchCompute(cs, kernel, (w + FastTile - 1) / FastTile, (h + FastTile - 1) / FastTile, 1);
                }
                void SetUpsampleSource(int w, int h)
                {
                    cmd.SetComputeIntParam(cs, "_inW", w); cmd.SetComputeIntParam(cs, "_inH", h);
                }

                cmd.SetComputeTextureParam(cs, _kEncodeLR, "_LRColor", lr);
                cmd.SetComputeTextureParam(cs, _kEncodeLR, "_Depth", depth != null ? depth : lr);
                LayerConv(_kEncodeLR,   _cwE0, null,  null, _uE0,  _uD0, _lrW, _lrH);
                LayerConv(_kConv8Pool,  _cwE1, _uD0,  null, _uE1,  _uD1, lw2,  lh2);
                LayerConv(_kConv8,      _cwB,  _uD1,  null, _uBN,  null, lw4,  lh4);
                SetUpsampleSource(lw4, lh4);
                LayerConv(_kConv8Up,    _cwD1, _uBN,  _uE1, _uDe1, null, lw2,  lh2);
                SetUpsampleSource(lw2, lh2);
                LayerConv(_kConv8Up,    _cwD0, _uDe1, _uE0, _L2h,  null, _lrW, _lrH);
            }
            else
            {
                SetRes(cmd, cs, _lrW, _lrH);
                cmd.SetComputeVectorParam(cs, "_ZBufferParams", zbuf);
                cmd.SetComputeTextureParam(cs, _kUNetLoad, "_LRColor", lr);
                cmd.SetComputeTextureParam(cs, _kUNetLoad, "_Depth", depth != null ? depth : lr);
                bool lrGbufMode = _gbMode == NeuralUpscalerOptions.GBufferMode.LRLatent;
                cmd.SetComputeIntParam(cs, "_lrGbuf", lrGbufMode ? 1 : 0);
                cmd.SetComputeIntParam(cs, "_lrGbufValid", lrGb0 != null && lrGb2 != null ? 1 : 0);
                cmd.SetComputeTextureParam(cs, _kUNetLoad, "_LRGBuffer0", lrGb0 != null ? lrGb0 : lr);
                cmd.SetComputeTextureParam(cs, _kUNetLoad, "_LRGBuffer2", lrGb2 != null ? lrGb2 : lr);
                cmd.SetComputeVectorParam(cs, "_ZBufferParams", zbuf);
                cmd.SetComputeBufferParam(cs, _kUNetLoad, "_COut", _uIn0);
                cmd.DispatchCompute(cs, _kUNetLoad, lgx, lgy, 1);

                Conv (_uIn0, _uE0, LR_IN, _HID, _owE0, _obE0, _lrW, _lrH);
                Pool (_uE0,  _uD0,             _lrW, _lrH, lw2, lh2);
                Conv (_uD0,  _uE1, _HID, _HID, _owE1, _obE1, lw2,  lh2 );
                Pool (_uE1,  _uD1,             lw2,  lh2,  lw4, lh4);
                Conv (_uD1,  _uBN, _HID, _HID, _owB,  _obB,  lw4,  lh4 );
                UpAdd(_uBN,  _uE1, _uU1,       lw4,  lh4,  lw2, lh2);
                Conv (_uU1,  _uDe1,_HID, _HID, _owD1, _obD1, lw2,  lh2 );
                UpAdd(_uDe1, _uE0, _uU0,       lw2,  lh2,  _lrW, _lrH);
                Conv (_uU0,  _L2h, _HID, _HID, _owD0, _obD0, _lrW, _lrH);
            }

            SetRes(cmd, cs, _fullW, _fullH);
            cmd.SetComputeIntParam(cs, "_histBase", 0);
            cmd.SetComputeTextureParam(cs, _kWarp, "_History", read);
            if (motion != null) cmd.SetComputeTextureParam(cs, _kWarp, "_Motion", motion);
            cmd.SetComputeTextureParam(cs, _kWarp, "_LRColor", lr);
            cmd.SetComputeBufferParam(cs, _kWarp, "_Out", _Hist3);
            cmd.DispatchCompute(cs, _kWarp, tgx, tgy, 1);

            cmd.SetComputeIntParam(cs, "_srcW", _lrW); cmd.SetComputeIntParam(cs, "_srcH", _lrH);
            cmd.SetComputeBufferParam(cs, kHR, "_Weights", _weights);
            cmd.SetComputeBufferParam(cs, kHR, "_WeightsHR", _weightsHR);
            cmd.SetComputeBufferParam(cs, kHR, "_WeightsHRh", _weightsHRh);
            cmd.SetComputeBufferParam(cs, kHR, "_L2", _L2h);
            cmd.SetComputeBufferParam(cs, kHR, "_Hist3", _Hist3);
            cmd.SetComputeTextureParam(cs, kHR, "_LRColor", lr);
            if (motion != null) cmd.SetComputeTextureParam(cs, kHR, "_Motion", motion);
            cmd.SetComputeIntParam(cs, "_hrGuide", hrGuideMode ? 1 : 0);
            bool haveGbuf = NeuralHRGuide.Normal != null && NeuralHRGuide.Albedo != null && NeuralHRGuide.Depth != null;
            cmd.SetComputeTextureParam(cs, kHR, "_HRNormal", haveGbuf ? NeuralHRGuide.Normal : lr);
            cmd.SetComputeTextureParam(cs, kHR, "_HRAlbedo", haveGbuf ? NeuralHRGuide.Albedo : lr);
            cmd.SetComputeTextureParam(cs, kHR, "_HRDepth",  haveGbuf ? NeuralHRGuide.Depth  : (depth != null ? depth : lr));
            if (hrGuideMode && !haveGbuf && _warnGbufOnce) { Debug.LogWarning("[NeuralUpscaler] HR G-buffer guide textures not available — add the Neural HR Guide renderer feature. Output will be wrong (model trained WITH the guide)."); _warnGbufOnce = false; }
            cmd.SetComputeVectorParam(cs, "_EffBias", new Vector4(
                _hbias[0] + jx * _jfX[0] + jy * _jfY[0],
                _hbias[1] + jx * _jfX[1] + jy * _jfY[1],
                _hbias[2] + jx * _jfX[2] + jy * _jfY[2],
                _hbias[3] + jx * _jfX[3] + jy * _jfY[3]));
            cmd.SetComputeTextureParam(cs, kHR, "_OutTex", write);
            cmd.SetComputeTextureParam(cs, kHR, "_PresentTex", output);
            if (_cwHR != null) cmd.SetComputeConstantBufferParam(cs, "HRConvWeights", _cwHR, 0, _cwHR.count * _cwHR.stride);
            cmd.DispatchCompute(cs, kHR, tgx, tgy, 1);

            if (_kSharpen >= 0 && _o.spatialSharpenEnabled && _o.spatialSharpenAmount > 0f)
            {
                cmd.SetComputeFloatParam(cs, "_sharpenSpatial", _o.spatialSharpenAmount);
                SetRes(cmd, cs, _fullW, _fullH);
                cmd.SetComputeTextureParam(cs, _kSharpen, "_OutTex", write);
                cmd.SetComputeTextureParam(cs, _kSharpen, "_PresentTex", output);
                cmd.DispatchCompute(cs, _kSharpen, hgx, hgy, 1);
            }
        }

        static void SetRes(CommandBuffer cmd, ComputeShader cs, int w, int h)
        {
            cmd.SetComputeIntParam(cs, "_W", w); cmd.SetComputeIntParam(cs, "_H", h);
        }
    }
}
#endif
