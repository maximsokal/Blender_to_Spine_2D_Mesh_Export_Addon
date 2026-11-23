# Blender to Spine2D Mesh Exporter

![Blender to Spine2D Mesh Exporter](https://raw.githubusercontent.com/maximsokal/Blender_to_Spine_2D_Mesh_Export_Addon/main/assets/cover.png)

**Blender to Spine2D Mesh Exporter** is an open-source Blender extension that converts Blender Mesh objects into Spine-ready JSON, weighted mesh attachments, baked or camera-rendered textures, generated animation controls, and optional texture sequences.

This Wiki documents the maintained **0.154.0** release. The source of truth is the [documentation in the main repository](https://github.com/maximsokal/Blender_to_Spine_2D_Mesh_Export_Addon/tree/main/docs).

> **Compatibility:** Blender **5.2+**; Windows is the currently tested desktop platform. Public standalone exports support Spine **3.8, 4.0, 4.1, 4.2 and 4.3** schema families. Each family's exact project patch version is configured in Blender Add-on Preferences.

## Start here

1. [Installation](Installation) — requirements, installing the extension ZIP, and configuring exact Spine versions.
2. [Usage](Usage) — step-by-step single-object and selected-object export.
3. [Settings Reference](Settings-Reference) — export mode, projection, cut/seam, bake, camera, depth, sequence, and output settings.
4. [Troubleshooting](Troubleshooting) — diagnose blockers and failed or visually incorrect exports.
5. [Examples](Examples) — sample Blender scenes and recommended validation steps.

## Choose an export mode

| Mode | Use when | Result |
| --- | --- | --- |
| **Normal / UV Segments** | You need source-derived, deformable mesh attachments. | Segmented topology, generated `SpineBakeUV`, semantic bake, weighted meshes, and a Spine rig. |
| **Camera Projection** | You want the object's rendered camera appearance as a flat result. | Cropped camera texture with a screen-space mesh attachment. |
| **Depth Camera Projection** | You want a camera-rendered look with limited depth deformation. | A bounded 2.5D relief mesh with generated weighted vertex bones; optional parallax reserve views. |

Normal / UV Segments offers six signed-axis projections (`+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z`) plus **Active Camera — Object Root Bone** and **Active Camera — Camera Root Bone**.

## Quick start

1. Download the release archive from [Releases](https://github.com/maximsokal/Blender_to_Spine_2D_Mesh_Export_Addon/releases).
2. In Blender 5.2+, open **Edit > Preferences > Extensions > Install from Disk** and select the ZIP without unpacking it.
3. Configure your exact Spine project patch under **Add-on Preferences > Spine project JSON versions**.
4. Save your `.blend`, select Mesh objects in **Object Mode**, then open **3D View > Sidebar > Blender to Spine2D Mesh Exporter**.
5. Select the export mode, choose the Spine family, and confirm the **Exact JSON version** matches your project.
6. Configure **Bake > Texture size** and other relevant settings; run **Analyze** and resolve blockers.
7. Export and import the resulting JSON together with its matching image files into Spine.

For details and edge cases, follow the [Usage guide](Usage).

## Understand the output

A typical static single-object export contains:

```text
<ObjectName>_merged_spine_<exact-version>.json
images/<ObjectName>_Baked.png
```

Texture sequences produce numbered PNG files. Sequence representation differs between Spine versions. The exporter validates staged output and attempts to roll back partial installation failures.

See [Output Format](Output-Format) and [Rig Profiles](Rig-Profiles).

## Important boundaries

- **Analyze** is the first diagnostic step and does not commit final export files.
- For **Normal / UV Segments**, geometry generated only by unapplied modifiers is not automatically included. Apply or convert modifiers when that geometry is required.
- Camera-dependent modes need a valid active **Perspective** or **Orthographic** camera.
- Depth Camera Projection preserves sampled visible relief, not a complete freely rotatable 3D object; large later rotations may expose unrepresented surfaces.
- Selected-object standalone export is public. Connected/mixed compositions are restricted development routes, not general public export options.
- Keep a backup of your Blender and Spine projects and verify output in the exact target Spine version.

## All documentation

**For artists:** [Installation](Installation) · [Usage](Usage) · [Settings Reference](Settings-Reference) · [Troubleshooting](Troubleshooting) · [Examples](Examples)

**For technical details:** [Documentation Index](Documentation) · [Architecture](Architecture) · [Rig Profiles](Rig-Profiles) · [Output Format](Output-Format) · [Testing](Testing) · [Blender Extensions Submission](Blender-Extensions-Submission) · [Contributing](Contributing)

## Community and licensing

[Source code](https://github.com/maximsokal/Blender_to_Spine_2D_Mesh_Export_Addon) · [Report a bug / suggest a feature](https://github.com/maximsokal/Blender_to_Spine_2D_Mesh_Export_Addon/issues) · [Releases](https://github.com/maximsokal/Blender_to_Spine_2D_Mesh_Export_Addon/releases) · [Support the research](https://patreon.com/MaximSokolenko)

The extension is licensed under **GNU GPL v3.0 or later**. Spine Editor and its runtimes are subject to Esoteric Software's applicable licenses.
