// WinterDemoCapture.cs  (위치: Assets/Editor/)
//
// 메뉴 Tools > Winter Demo Capture 를 누르면 BlazePose 장면의 Mixamo 캐릭터에
// final_project_winter/results/demo/*_motion.csv (p4_predict.py 결과)를 재생해
// 초록 배경(크로마키) 영상을 results/demo/unity/<이름>_unity.mp4 로 저장한다.
// 경기장 배경, 예측 표시, 원본 영상 합성은 Python(scripts/make_demo.py)에서 한다.
//
// - 리타게팅은 기존 코드(BlazeDataExtraction.UpdateBlazePose)를 그대로 사용한다.
// - 캐릭터 외의 물체(바닥 등)는 숨기고, 카메라 배경을 초록색으로 칠한다.
// - 장면은 저장하지 않고, 끝나면 다시 불러와 원래 상태로 되돌린다.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using Unity.Collections;
using UnityEditor;
using UnityEditor.Media;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class WinterDemoCapture
{
    const string Title = "Winter Demo Capture";
    const string ScenePath = "Assets/Scenes/BlazePose.unity";
    const int Size = 1080;               // 정사각형 화면
    const float MinDistance = 6f;
    const float Margin = 0.6f;           // 캐릭터 주변 여백 (Unity 단위)
    static readonly Color Key = new Color(0f, 1f, 0f, 1f);

    [MenuItem("Tools/Winter Demo Capture")]
    static void Run()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode)
        {
            EditorUtility.DisplayDialog(Title, "Play 모드를 끈 뒤 다시 실행하세요.", "확인");
            return;
        }

        string projectDir = Directory.GetParent(Application.dataPath).FullName;
        string demoDir = Path.GetFullPath(Path.Combine(
            projectDir, "../../AI_ML_Python_Final/final_project_winter/results/demo"));
        if (!Directory.Exists(demoDir))
        {
            demoDir = EditorUtility.OpenFolderPanel("results/demo 폴더를 선택하세요", projectDir, "");
            if (string.IsNullOrEmpty(demoDir)) return;
        }
        string[] csvs = Directory.GetFiles(demoDir, "*_motion.csv");
        Array.Sort(csvs);
        if (csvs.Length == 0)
        {
            EditorUtility.DisplayDialog(Title, "*_motion.csv 가 없습니다:\n" + demoDir, "확인");
            return;
        }
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;

        string previousScene = SceneManager.GetActiveScene().path;
        string outDir = Path.Combine(demoDir, "unity");
        Directory.CreateDirectory(outDir);

        bool asyncShader = ShaderUtil.allowAsyncCompilation;
        GameObject cameraObject = null;
        RenderTexture renderTarget = null, resolved = null;
        Texture2D frameTexture = null;
        BlazePoseSkeletonBuilder builder = null;
        bool cancelled = false;

        try
        {
            ShaderUtil.allowAsyncCompilation = false;
            Scene scene = EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);

            BlazeDataExtraction player = FindInScene<BlazeDataExtraction>(scene);
            if (player == null) throw new Exception("장면에서 BlazeDataExtraction을 찾지 못했습니다.");
            Actor character = player.Character;
            if (character == null) throw new Exception("BlazeDataExtraction의 Character가 비어 있습니다.");
            Animator animator = character.GetComponentInChildren<Animator>();
            if (animator == null || !animator.isHuman)
                throw new Exception("Character에 Humanoid Animator가 없습니다.");
            Camera sceneCamera = Camera.main;
            if (sceneCamera == null)
                foreach (GameObject root in scene.GetRootGameObjects())
                    if ((sceneCamera = root.GetComponentInChildren<Camera>(true)) != null) break;
            if (sceneCamera == null) throw new Exception("카메라를 찾지 못했습니다.");

            builder = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
            builder.BuildHumanoidMapping(character, animator);
            if (builder.boneMap.Count < 15)
                throw new Exception("본 매핑이 부족합니다: " + builder.boneMap.Count + "개");
            player.CaptureRestPose(builder);

            // 캐릭터만 보이게 (바닥·뼈대 그리기 끄기)
            foreach (GameObject root in scene.GetRootGameObjects())
            {
                foreach (Renderer r in root.GetComponentsInChildren<Renderer>(true))
                    if (!r.transform.IsChildOf(character.transform)) r.enabled = false;
                foreach (Actor a in root.GetComponentsInChildren<Actor>(true))
                {
                    a.DrawRoot = a.DrawSkeleton = a.DrawTransforms = false;
                    a.DrawVelocities = a.DrawAccelerations = a.DrawForces = a.DrawHistory = false;
                }
            }
            foreach (SkinnedMeshRenderer smr in character.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                smr.forceMatrixRecalculationPerRender = true;
                smr.updateWhenOffscreen = true;
            }

            renderTarget = new RenderTexture(Size, Size, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            renderTarget.antiAliasing = 4;
            resolved = new RenderTexture(Size, Size, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            frameTexture = new Texture2D(Size, Size, TextureFormat.RGBA32, false);
            cameraObject = new GameObject("WinterDemoCamera");
            Camera camera = cameraObject.AddComponent<Camera>();
            camera.CopyFrom(sceneCamera);
            camera.enabled = false;
            camera.targetTexture = renderTarget;
            camera.aspect = 1f;
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = Key;

            for (int n = 0; n < csvs.Length && !cancelled; n++)
            {
                string name = Path.GetFileName(csvs[n]).Replace("_motion.csv", "");
                Vector3[][] data = ReadCsv(csvs[n]);
                FrameCamera(camera, sceneCamera, data, player.human_size_scale);

                var h264 = new H264EncoderAttributes
                {
                    gopSize = 30, numConsecutiveBFrames = 0, profile = VideoEncodingProfile.H264High
                };
                var video = new VideoTrackEncoderAttributes(h264)
                {
                    frameRate = new MediaRational(30, 1), width = Size, height = Size, targetBitRate = 20000000
                };
                using (var encoder = new MediaEncoder(Path.Combine(outDir, name + "_unity.mp4"), video))
                {
                    for (int f = 0; f < data.Length; f++)
                    {
                        player.UpdateBlazePose(builder, data[f]);
                        camera.Render();
                        Graphics.Blit(renderTarget, resolved);
                        RenderTexture.active = resolved;
                        frameTexture.ReadPixels(new Rect(0, 0, Size, Size), 0, 0, false);
                        RenderTexture.active = null;
                        MakeOpaque(frameTexture);
                        frameTexture.Apply(false);
                        if (!encoder.AddFrame(frameTexture))
                            throw new Exception("영상 프레임 저장 실패: " + name + " " + f);
                        if (f == 60)
                            File.WriteAllBytes(Path.Combine(outDir, name + "_f0060.png"), frameTexture.EncodeToPNG());
                        if (EditorUtility.DisplayCancelableProgressBar(Title,
                                $"{name} ({n + 1}/{csvs.Length})  {f + 1} / {data.Length}", (f + 1f) / data.Length))
                        {
                            cancelled = true;
                            break;
                        }
                    }
                }
            }
            File.WriteAllText(Path.Combine(outDir, "capture_log.txt"),
                (cancelled ? "cancelled" : "done") + "\nclips=" + csvs.Length +
                "\nhuman_size_scale=" + player.human_size_scale.ToString(CultureInfo.InvariantCulture));
        }
        catch (Exception e)
        {
            Debug.LogException(e);
            File.WriteAllText(Path.Combine(outDir, "capture_error.txt"), e.ToString());
            EditorUtility.ClearProgressBar();
            EditorUtility.DisplayDialog(Title, "실패했습니다.\n" + e.Message, "확인");
            return;
        }
        finally
        {
            EditorUtility.ClearProgressBar();
            RenderTexture.active = null;
            ShaderUtil.allowAsyncCompilation = asyncShader;
            if (cameraObject != null) UnityEngine.Object.DestroyImmediate(cameraObject);
            if (renderTarget != null) UnityEngine.Object.DestroyImmediate(renderTarget);
            if (resolved != null) UnityEngine.Object.DestroyImmediate(resolved);
            if (frameTexture != null) UnityEngine.Object.DestroyImmediate(frameTexture);
            if (builder != null) UnityEngine.Object.DestroyImmediate(builder);
            EditorSceneManager.OpenScene(string.IsNullOrEmpty(previousScene) ? ScenePath : previousScene,
                OpenSceneMode.Single);
        }
        EditorUtility.DisplayDialog(Title, (cancelled ? "중간에 취소했습니다.\n" : "완료했습니다.\n") + outDir, "확인");
        EditorUtility.RevealInFinder(Path.Combine(outDir, "capture_log.txt"));
    }

    // CSV: frame,landmark,x,y,z,visibility
    static Vector3[][] ReadCsv(string path)
    {
        string[] lines = File.ReadAllLines(path);
        var frames = new List<Vector3[]>();
        for (int i = 1; i < lines.Length; i++)
        {
            if (string.IsNullOrWhiteSpace(lines[i])) continue;
            string[] c = lines[i].Split(',');
            int frame = int.Parse(c[0], CultureInfo.InvariantCulture);
            int joint = int.Parse(c[1], CultureInfo.InvariantCulture);
            while (frames.Count <= frame) frames.Add(new Vector3[33]);
            frames[frame][joint] = new Vector3(
                float.Parse(c[2], CultureInfo.InvariantCulture),
                float.Parse(c[3], CultureInfo.InvariantCulture),
                float.Parse(c[4], CultureInfo.InvariantCulture));
        }
        return frames.ToArray();
    }

    // 영상 전체 동작이 화면 안에 들어오도록 카메라 위치를 정한다 (영상 하나 안에서는 고정).
    static void FrameCamera(Camera camera, Camera sceneCamera, Vector3[][] data, float scale)
    {
        float minX = float.MaxValue, maxX = float.MinValue, minY = float.MaxValue, maxY = float.MinValue;
        float maxZ = float.MinValue;
        foreach (Vector3[] pose in data)
        {
            foreach (Vector3 q in pose)
            {
                Vector3 p = new Vector3(-q.x, q.y, -q.z) * scale;   // ConvertBlazeToUnity 와 같은 변환
                minX = Mathf.Min(minX, p.x); maxX = Mathf.Max(maxX, p.x);
                minY = Mathf.Min(minY, p.y); maxY = Mathf.Max(maxY, p.y);
            }
            maxZ = Mathf.Max(maxZ, -(pose[23].z + pose[24].z) * 0.5f * scale);
        }
        float tan = Mathf.Tan(sceneCamera.fieldOfView * 0.5f * Mathf.Deg2Rad);
        float half = Mathf.Max(maxX - minX, maxY - minY) * 0.5f + Margin;
        float distance = Mathf.Max(MinDistance, half / tan);
        Vector3 center = new Vector3((minX + maxX) * 0.5f, (minY + maxY) * 0.5f, maxZ);
        camera.transform.position = center + new Vector3(0f, 0f, distance);
        camera.transform.rotation = Quaternion.Euler(0f, 180f, 0f);
    }

    static void MakeOpaque(Texture2D texture)
    {
        NativeArray<Color32> pixels = texture.GetRawTextureData<Color32>();
        for (int i = 0; i < pixels.Length; i++)
        {
            Color32 c = pixels[i];
            c.a = 255;
            pixels[i] = c;
        }
    }

    static T FindInScene<T>(Scene scene) where T : Component
    {
        foreach (GameObject root in scene.GetRootGameObjects())
        {
            T found = root.GetComponentInChildren<T>(true);
            if (found != null) return found;
        }
        return null;
    }
}
