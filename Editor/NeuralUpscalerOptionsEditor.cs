#if ENABLE_UPSCALER_FRAMEWORK
using UnityEditor;

[CustomEditor(typeof(NeuralUpscaling.Inference.NeuralUpscalerOptions))]
public class NeuralUpscalerOptionsEditor : UpscalerOptionsEditor { }
#endif
