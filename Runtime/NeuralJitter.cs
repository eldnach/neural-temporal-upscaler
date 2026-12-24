using UnityEngine;

namespace NeuralUpscaling
{
    public static class NeuralJitter
    {
        const int PhaseCount = 32;

        static float RadicalInverse(int i, int baseN)
        {
            float f = 1f, r = 0f;
            while (i > 0) { f /= baseN; r += f * (i % baseN); i /= baseN; }
            return r;
        }

        public static Vector2 Offset(int frameIndex)
        {
            int i = ((frameIndex % PhaseCount) + PhaseCount) % PhaseCount + 1;
            return new Vector2((RadicalInverse(i, 2) - 0.5f), (RadicalInverse(i, 3) - 0.5f));
        }
    }
}
