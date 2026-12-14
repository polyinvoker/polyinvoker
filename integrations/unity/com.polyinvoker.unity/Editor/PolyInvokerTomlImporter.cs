using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using UnityEditor;
using UnityEditor.AssetImporters;
using UnityEngine;

namespace PolyInvoker.Unity.Editor
{
    /// <summary>
    /// Compiles PolyInvoker declarative `.polyi` (or right-clicked `.toml`) recipes straight into Unity-ready
    /// `.glb` assets via `polyi eval --target unity`, applying URP vertex colors and `UCX_` convex colliders.
    /// </summary>
    [ScriptedImporter(1, "polyi")]
    public sealed class PolyInvokerRecipeImporter : ScriptedImporter
    {
        public const string CliPathPrefKey = "PolyInvoker.CliPath";

        [Tooltip("Optional key=value parameter overrides passed to `polyi eval -p key=value` (one per line).")]
        [TextArea(2, 6)]
        public string paramOverrides = "";

        [Tooltip("Optional target node name overriding `[output].target`.")]
        public string targetNode = "";

        [Tooltip("Also export hardware GPU instancing (`EXT_mesh_gpu_instancing`) for glTFast.")]
        public bool gpuInstancing = true;

        public override void OnImportAsset(AssetImportContext ctx)
        {
            var absRecipe = Path.GetFullPath(ctx.assetPath);
            var outGlbRel = Path.ChangeExtension(ctx.assetPath, ".glb");
            var outGlbAbs = Path.GetFullPath(outGlbRel);

            var ok = CompileRecipeToGlb(absRecipe, outGlbAbs, targetNode, paramOverrides, gpuInstancing, out var log);
            var textAsset = new TextAsset(File.ReadAllText(absRecipe));
            ctx.AddObjectToAsset("recipe", textAsset);
            ctx.SetMainObject(textAsset);

            if (!ok)
            {
                ctx.LogImportError($"[PolyInvoker] Failed to compile '{ctx.assetPath}':\n{log}");
            }
            else
            {
                EditorApplication.delayCall += () => AssetDatabase.ImportAsset(outGlbRel, ImportAssetOptions.ForceUpdate);
            }
        }

        [MenuItem("Assets/PolyInvoker/Compile Selected .toml to Unity .glb", false, 10)]
        private static void CompileSelectedToml()
        {
            foreach (var obj in Selection.objects)
            {
                var relPath = AssetDatabase.GetAssetPath(obj);
                if (string.IsNullOrEmpty(relPath) ||
                    (!relPath.EndsWith(".toml", StringComparison.OrdinalIgnoreCase) &&
                     !relPath.EndsWith(".polyi", StringComparison.OrdinalIgnoreCase)))
                {
                    continue;
                }
                var absRecipe = Path.GetFullPath(relPath);
                var outRel = Path.ChangeExtension(relPath, ".glb");
                var outAbs = Path.GetFullPath(outRel);

                if (CompileRecipeToGlb(absRecipe, outAbs, null, null, true, out var log))
                {
                    UnityEngine.Debug.Log($"[PolyInvoker] Compiled '{relPath}' -> '{outRel}'");
                    AssetDatabase.ImportAsset(outRel, ImportAssetOptions.ForceUpdate);
                }
                else
                {
                    UnityEngine.Debug.LogError($"[PolyInvoker] CLI compile failed for '{relPath}':\n{log}");
                }
            }
        }

        public static bool CompileRecipeToGlb(
            string absRecipePath,
            string absOutGlbPath,
            string targetNodeName,
            string overridesMultiline,
            bool useGpuInstancing,
            out string outputLog)
        {
            var cli = EditorPrefs.GetString(CliPathPrefKey, "polyi");
            var args = new List<string>
            {
                "eval",
                Quote(absRecipePath),
                "--target", "unity",
                "--out", Quote(absOutGlbPath)
            };
            if (useGpuInstancing)
            {
                args.Add("--gpu-instancing");
            }
            if (!string.IsNullOrWhiteSpace(targetNodeName))
            {
                args.Add("--node");
                args.Add(Quote(targetNodeName.Trim()));
            }
            if (!string.IsNullOrWhiteSpace(overridesMultiline))
            {
                foreach (var rawLine in overridesMultiline.Split('\n'))
                {
                    var line = rawLine.Trim();
                    if (line.Length == 0 || line.StartsWith("#")) continue;
                    args.Add("-p");
                    args.Add(Quote(line));
                }
            }

            var psi = new ProcessStartInfo
            {
                FileName = cli,
                Arguments = string.Join(" ", args),
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
            };

            try
            {
                using var proc = Process.Start(psi);
                if (proc == null)
                {
                    outputLog = $"Failed to launch '{cli}'. Ensure `polyi` is on PATH or set EditorPrefs '{CliPathPrefKey}'.";
                    return false;
                }
                var stdout = proc.StandardOutput.ReadToEnd();
                var stderr = proc.StandardError.ReadToEnd();
                proc.WaitForExit();
                outputLog = string.IsNullOrEmpty(stderr) ? stdout : $"{stderr}\n{stdout}";
                return proc.ExitCode == 0;
            }
            catch (Exception ex)
            {
                outputLog = $"Could not execute '{cli}': {ex.Message}";
                return false;
            }
        }

        private static string Quote(string s) => "\"" + s.Replace("\"", "\\\"") + "\"";
    }
}
