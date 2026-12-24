#if ENABLE_UPSCALER_FRAMEWORK
using UnityEngine.Rendering;

namespace NeuralUpscaling.Inference
{
    public static class NeuralHRGuide
    {
        public static RTHandle Normal;
        public static RTHandle Albedo;
        public static RTHandle Depth;
        public static int Width, Height;
    }
}
#endif
