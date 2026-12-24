using UnityEngine;

namespace NeuralUpscaling.Inference
{
    public class NeuralUpscaleWeightsAsset : ScriptableObject
    {
        public byte[] data;

        public int FloatCount => data == null ? 0 : data.Length / 4;
    }
}
