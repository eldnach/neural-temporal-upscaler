using System.IO;
using UnityEditor.AssetImporters;
using UnityEngine;
using NeuralUpscaling.Inference;

[ScriptedImporter(version: 1, ext: "weights")]
public class NeuralUpscaleWeightsImporter : ScriptedImporter
{
    public override void OnImportAsset(AssetImportContext ctx)
    {
        var asset = ScriptableObject.CreateInstance<NeuralUpscaleWeightsAsset>();
        asset.data = File.ReadAllBytes(ctx.assetPath);
        asset.name = Path.GetFileNameWithoutExtension(ctx.assetPath);
        ctx.AddObjectToAsset("main", asset);
        ctx.SetMainObject(asset);
    }
}
