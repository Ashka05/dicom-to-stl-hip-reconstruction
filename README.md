# Dicom-to-STL-hip-reconstruction
Python pipeline for reconstructing a 3D hip joint model from CT DICOM data using segmentation and marching cubes, exported as STL.

# Hip Joint 3D Reconstruction — DICOM to STL 
**Data Source:** TCIA (The Cancer Imaging Archive)  
**Language:** Python 3.11 (here 3.11.9)| **Output:** `output/final_pelvis_model.stl`

---

## Assignment Brief

Build a Python pipeline that takes an open-source CT scan of an adult hip joint in DICOM format and produces a 3D model of the bone exported as an STL file.

| Task | Requirement |
|------|-------------|
| Data Acquisition | Obtain a CT dataset of an adult hip from an open repository (TCIA). Must be in DICOM format. |
| DICOM Loading | Read each `.dcm` file, extract pixel arrays, apply HU conversion (`pixel × RescaleSlope + RescaleIntercept`), sort slices by physical Z position, stack into a 3D numpy array. |
| Segmentation | Apply bone HU threshold, clean up with morphological operations and connected component analysis to isolate hip bones. |
| Mesh Extraction | Use marching cubes algorithm to extract a surface mesh from the binary bone mask. |
| STL Export | Write mesh to STL preserving physical dimensions in millimetres. |
| Implementation Notes | Handle HU windowing, sort by physical Z position, smooth mesh to reduce staircase artefacts. |

---

## Aim

To reconstruct a 3D surface model of the adult pelvic bone from a clinical CT scan using open-source Python libraries, without any proprietary software. The pipeline reads DICOM files, converts pixel data to Hounsfield Units (HU), segments bone, and exports a binary STL mesh.

---

## Background Research

### Hip Joint — Clinical Context

The hip is a ball-and-socket joint. The femoral head (ball) sits inside the acetabulum (socket). Radiologists and orthopaedic surgeons assess this joint by measuring specific angles. Two conditions are commonly diagnosed from hip CT:

- **Hip Dysplasia** — socket too shallow. Measured using the Centre-Edge (CE) angle. Normal > 25°; dysplasia < 20°.
- **Femoroacetabular Impingement (FAI)** — abnormal femoral head or socket rim shape causing arthritis. Detected using alpha angle (cam type) or CE angle (pincer type).

Understanding this early on meant the pipeline was designed with measurement in mind from the start — not just visual rendering.

### Key Literature

| Source | What It Covers | Takeaway |
|--------|---------------|----------|
| Han et al. 2019 — IOP Phys. Med. Biol. [doi:10.1088/1361-6560/ab1456](https://doi.org/10.1088/1361-6560/ab1456) | Statistical Shape Model (SSM) of the pelvis built from 40 CT scans from TCIA. Active shape model fitting achieves surface RMSE of 1.8 ± 0.2 mm. | Confirmed threshold + region growing is the standard baseline. Their `atlas/` folder is included as reference geometry. |
| I-STAR PelvisAtlas [github.com/ISTAR/PelvisAtlas](https://github.com/ISTAR/PelvisAtlas) | 40-subject atlas with SSM (.h5), segmentation STLs, surface meshes (5000-vertex VTK), surgical trajectory STLs. | Reference geometry for future atlas comparison. `atlas/` directory contains SSM, segmentation, and trajectory data. |
| Fox, Bedi & Rodeo 2009 — PMC3445147 | Articular cartilage is 2–4 mm thick hyaline cartilage with HU range 100–400, overlapping with subchondral bone and synovial fluid. | Justification for disabling cartilage segmentation on standard CT. HU overlap means no reliable cartilage estimate without CTA. |

### Field Consultation — Orthopaedic Surgeon Q&A

Before writing any code, an orthopaedic-specialising medical student was consulted. Their questions directly shaped several design decisions:

| Question Raised | Clinical Basis | How the Code Addresses It |
|-----------------|---------------|--------------------------|
| CT cannot reliably segment cartilage on standard scans | Cartilage HU (100–400) overlaps with subchondral bone and synovial fluid. MRI or CTA needed (PMC3445147). | Cartilage segmentation disabled by default. Activates only if DICOM metadata contains `ContrastBolusAgent` tag. Warning printed on every run. |
| A 5mm shell around bone inflates into cartilage space | Hip cartilage is 2–4mm thick (PMC3445147). Shell starting at 0mm includes sclerotic bone surface. | No cartilage shell produced. `ball(2)` dilation is for mesh connectivity only — not a spatial measurement. |
| Downsampling compromises clinical measurements | Femoral head diameter and alpha angle need sub-mm accuracy. Downsampling to 256³ introduces multi-mm positional errors. | No downsampling on final output. Full resolution (41×512×512) preserved throughout. |
| Different scanners need automatic threshold adaptation | B60f bone kernel: bone HU 700–1900. B30f soft-tissue kernel: bone compressed to 300–543 HU. Fixed threshold fails on one protocol. | `detect_bone_peak()` histograms the 200–1200 HU range on every run and sets `HU_MIN` automatically from the scan's actual bone peak. |
| Add a physical scale reference to the STL model | Difficult for clinicians to assess bone uniformity without a spatial reference. | Bounding box dimensions printed on export. Future work: embed ruler geometry in STL coordinate space. |

---

## Data Source

### Dataset — TCIA via `hu_volume.pkl`

| Parameter | Value | Notes |
|-----------|-------|-------|
| TCIA Collection | StageII-Colorectal-CT | Colorectal surgery CT — always includes pelvis and hip in field of view |
| File Format | DICOM (.dcm) | `tcia_fetch.py` downloads via TCIA REST API |
| Cached Input | `hu_volume.pkl` | Pre-converted HU array + spacing. Skips download during development. |
| Volume Shape | (41, 512, 512) | Z × Y × X voxels |
| Voxel Spacing | sz=5.0mm \| sy=0.756mm \| sx=0.756mm | Anisotropic — 5mm slice thickness, 0.756mm in-plane |
| Physical Size | Z=205mm \| Y=387mm \| X=387mm | Full pelvic region including proximal femur |
| HU Range | −1024 to +3071 | Standard diagnostic CT range |

### Why This Dataset

- **Open access** — CC BY licence, no registration required
- **Correct anatomy** — colorectal surgery CT covers pelvis, acetabulum, and proximal femur in a single continuous scan
- **Standard diagnostic CT** — reliable HU values (not RT planning CT)
- **Complete DICOM metadata** — `RescaleSlope`, `RescaleIntercept`, `PixelSpacing`, `SliceThickness` all present

### Other Datasets Evaluated and Rejected

- **TCIA Pelvic-Reference-Data** — turned out to be a radiotherapy simulation CT (`NewSimCT` tag). HU scale shifted ~+700 HU for dose calculation. Bone peak appeared at −52 HU instead of +700 HU. No threshold adjustment could recover usable segmentation.
- **Harvard Dataverse — Visible Human Project (VHP)** — high quality (1mm isotropic) but split across two downloads: `VHMCT1mm-Hip` (Z=0–400mm) and `VHMCT1mm-Pelvis` (Z=400–540mm). Neither contains Z=540–700mm where the acetabulum and femoral head are located. A dataset with a gap over the target anatomy fails the coverage requirement regardless of quality elsewhere.

### The `hu_volume.pkl` Cache

```python
hu_volume.pkl = {"hu_volume": ndarray(41,512,512), "spacing": (5.0, 0.756, 0.756)}
```

Stores the 3D HU array and physical spacing extracted from the DICOM series. Using it directly skips the download step but does not bypass the DICOM loading logic — `load_dicom_series()` produces an identical pkl when run on the original DICOM files.

> 📥 **Direct Drive link (manual download):** [hu_volume.pkl — Google Drive](https://drive.google.com/file/d/1xGtRQy9x6UkYVBSp6a6Kr1dZ0se5Xj9M/view?usp=sharing)  
> *(File size: ~41 MB | Format: Python pickle | Type: Binary)*

**No manual download needed** — Cell 4 of the notebook auto-downloads `hu_volume.pkl` from Google Drive into the notebook folder using `gdown`. Simply run the cells in order and it will be fetched automatically if not already present.

```python
# What Cell 4 does automatically:
import gdown
from pathlib import Path

PKL_PATH = Path("hu_volume.pkl")

if not PKL_PATH.exists():
    print("hu_volume.pkl not found — downloading from Google Drive ...")
    FILE_ID = "1xGtRQy9x6UkYVBSp6a6Kr1dZ0se5Xj9M"
    gdown.download(
        f"https://drive.google.com/uc?id={FILE_ID}",
        str(PKL_PATH),
        quiet=False
    )
    print("✅ Downloaded hu_volume.pkl")
else:
    print("✅ hu_volume.pkl already present — skipping download")
```

`gdown` is installed automatically in Cell 1 alongside all other dependencies.

---

## Pipeline Architecture

The project is structured as a Jupyter Notebook (`.ipynb`). All pipeline steps run in sequence from Cell 4 onwards.

```
hu_volume.pkl  (or DICOM folder via TCIA download)
        │
        ▼
hip_joint_3d_reconstruction.ipynb   ← MAIN NOTEBOOK (run this)
        │
        ├─ Cell 4  load data
        │           auto-detects hu_volume.pkl or DICOM folder
        │           returns array shape (Z, Y, X), spacing (sz, sy, sx) mm
        │
        ├─ Cell 6  detect_bone_peak()       ← adaptive HU calibration
        │           histograms 200–1200 HU range
        │           finds dominant bone peak
        │           sets HU_MIN automatically per scan
        │
        ├─ Cell 7  run_clinical_checks()    ← surgeon + student review
        │           4 validation checks printed + saved as JSON
        │
        ├─ Cell 9  Threshold HU_MIN–1900    ← bone mask
        ├─ Cell 10 Morphological closing    ← fill intra-bone holes
        ├─ Cell 11 Connected components     ← keep top 5 structures
        ├─ Cell 12 Dilation ball(2)         ← bridge 5mm slice gaps
        ├─ Cell 13 Gaussian smooth σ=1      ← reduce staircase artefacts
        ├─ Cell 14 marching_cubes()         ← surface mesh, spacing in mm
        └─ Cell 15 trimesh STL export
                │
                ▼
        output/final_pelvis_model.stl
        output/steps/step1_raw_hu.png … step9_mesh_preview.png
        output/clinical_checks.json
```

---

## File Map

| File | Role |
|------|------|
| `hip_joint_3d_reconstruction.ipynb` | **Main notebook** — full pipeline DICOM → STL, run cell by cell |
| `hu_volume.pkl` | Intermediate cache: HU array + spacing tuple from DICOM *(download separately — see above)* |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |
| `tcia_fetch.py` | Downloads DICOM from TCIA (Cell 5 in notebook calls this logic inline) |
| `dicom_to_stl.py` | Original script version of the pipeline (for reference) |
| `core/hip_crop.py` | Crop + multi-view visualisation |
| `core/data_structures.py` | Shared data types |
| `core/utils.py` | Shared helpers |
| `tests/dry_run_test.py` | Local test — no GPU needed |
| `tests/verify_environment.py` | Environment/dependency check |
| `atlas/` | PelvisAtlas reference data (SSM, trajectories, table.csv) |
| `docs/SERVER_CHEATSHEET.md` | GPU server commands |
| `output/final_pelvis_model.stl` | **Output — 3D model** |
| `output/steps/*.png` | Step-by-step processing previews (9 images) |
| `output/clinical_checks.json` | Per-run clinical validation report |

---

## Quick Start

### Option A — Notebook (Recommended)

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download hu_volume.pkl from the Drive link above
#    Place it in the same folder as the notebook

# 3. Open notebook in VS Code
#    File → Open Folder → select project folder
#    Click Code.ipynb

# 4. Run All (Ctrl+Shift+P → "Run All Cells")
#    OR run cells 1, then 2 , then 3, then 4, then 5, skip 6 (already downloaded .pkl file), then 7->18 in order with Shift+Enter
```

### Option B — Download Fresh DICOM from TCIA

```powershell
# Skip Cell 4's pkl path — run Cell 5 instead to download directly
# Then continue from Cell 6 onwards
python tcia_fetch.py                          # standalone download script
```

### Viewing the Output STL

```
Option 1 — VS Code (recommended):
  Install extension: "3D Viewer for VSCode" by slevesque
  Click output/final_pelvis_model.stl in Explorer panel → opens inline

Option 2 — Windows 3D Viewer (no install needed):
  Navigate to output/ → double-click final_pelvis_model.stl ----------(recommended)

Option 3 — MeshLab (best quality, free):
  Download: meshlab.net
  File → Import Mesh → select final_pelvis_model.stl → rotate with mouse

Option 4 — Blender:
  File → Import → STL → select final_pelvis_model.stl
```

---

## Pipeline — Step by Step

### Step 1 — Load `hu_volume.pkl`

```python
data    = pickle.load(open('hu_volume.pkl', 'rb'))
hu      = data['hu_volume']   # (41, 512, 512) float32
spacing = data['spacing']     # (5.0, 0.756, 0.756) — Z first
sz, sy, sx = spacing
```

Spacing is stored Z-first following pydicom's DICOM convention (`slice_thickness, row_spacing, col_spacing`). Preserving this order is critical for correct physical scaling in the marching cubes step.

### Step 2 — Adaptive HU Threshold

```python
bone = (hu >= HU_MIN) & (hu <= 1900)
```

`HU_MIN` is set automatically by `detect_bone_peak()`. The 300–1900 range captures all bone types:

| Tissue | HU Range | Included |
|--------|----------|----------|
| Air | < −500 | No |
| Fat | −200 to 0 | No |
| Soft tissue | 0 to +300 | No |
| Cancellous bone | 300 – 700 | ✅ Yes |
| Cortical bone | 700 – 1000 | ✅ Yes |
| Dense bone | 1000 – 1900 | ✅ Yes |
| Metal / noise | > 1900 | No |

This yielded 198,776 bone voxels (1.8% of volume) on the TCIA dataset.

### Step 3 — Morphological Closing

```python
struct = ndimage.generate_binary_structure(3, 1)
closed = ndimage.binary_closing(bone, struct, iterations=3)
```

Fills the medullary canal and small holes inside cortical bone so the final mesh surface is closed and watertight.

### Step 4 — Connected Component Analysis (Keep Top 5)

```python
labeled, n = ndimage.label(closed)
sizes = ndimage.sum(closed, labeled, range(1, n+1))
top_5 = np.argsort(sizes)[::-1][:5]
clean = np.isin(labeled, [i+1 for i in top_5])
```

Retains only the five largest bone structures. Sub-voxel cartilage fragments in the ambiguous 300–400 HU zone are removed here (directly resolving Clinical Check 1).

| Component | Voxels | Anatomy |
|-----------|--------|---------|
| 1 | 110,142 | Pelvis — right |
| 2 | 95,932 | Pelvis — left |
| 3 | 5,479 | Sacrum |
| 4 | 3,918 | Femoral head — right |
| 5 | 2,363 | Femoral head — left |

### Step 5 — Binary Dilation `ball(2)`

```python
from skimage.morphology import ball
dilated = ndimage.binary_dilation(clean, structure=ball(2))
```

Bridges thin cortical bone walls across the 5mm slice gap. `ball(2)` reach in Z = 2 × 5.0mm = 10mm. **This is for mesh connectivity only — no cartilage estimate is produced** (resolves Clinical Check 2).

### Step 6 — Gaussian Smoothing

```python
smoothed = gaussian_filter(dilated.astype(np.float32), sigma=1.0)
```

Softens the binary mask before meshing. Without this, marching cubes produces a jagged staircase surface at individual voxel boundaries. σ=1.0 preserves anatomical shape while removing voxel-level artefacts.

### Step 7 — Marching Cubes with Physical Spacing

```python
verts, faces, normals, _ = marching_cubes(
    smoothed, level=0.5,
    spacing=(sz, sy, sx)   # (5.0, 0.756, 0.756) mm
)
```

`spacing=(sz, sy, sx)` is passed directly from the pkl tuple. Each vertex is output in real mm coordinates with no separate axis-mapping step.

### Step 8 — Visualisation (9 PNGs)

Each pipeline step produces an axial + coronal + sagittal diagnostic PNG saved to `output/steps/`. The final PNG (`step9_mesh_preview.png`) shows the 3D mesh vertex projections from three orthogonal planes.

### Step 9 — STL Export

```python
import trimesh
mesh = trimesh.Trimesh(vertices=verts, faces=faces)
mesh.export('output/final_pelvis_model.stl')
```

Binary STL format, physically scaled in millimetres. Bounding box: Z=205mm, Y=387mm, X=387mm.

---

## Libraries Used

| Library | Version | Role | Why This Library |
|---------|---------|------|-----------------|
| scikit-image | ≥ 0.21.0 | `marching_cubes()` + `ball()` | Accepts `spacing=(sz,sy,sx)` in Z-Y-X order matching the numpy array. Eliminates the axis-order bug that caused VTK to produce a 2560mm pancake. |
| scipy | ≥ 1.11.0 | `label()`, `binary_closing()`, `binary_dilation()`, `gaussian_filter()` | All morphological operations in one package. |
| numpy | ≥ 1.26.0, < 2.0 | Array operations | Pinned < 2.0 for compatibility with VTK 9.x and SimpleITK. |
| pydicom | ≥ 2.4.0 | Read `.dcm` files, extract HU metadata | Handles full DICOM tag namespace for HU conversion and slice ordering by `ImagePositionPatient`. |
| trimesh | current | STL export | Simple API: `trimesh.Trimesh(vertices, faces).export(path)`. Handles binary STL format correctly with no additional configuration. |
| matplotlib | ≥ 3.7.0 | Step-by-step PNG visualisations | Lightweight, no GUI window required. |
| requests | ≥ 2.31.0 | TCIA REST API download | Used in Cell 5 (TCIA download). |

### Technology Decision — scikit-image vs VTK FlyingEdges3D

VTK FlyingEdges3D is the industry standard (used in 3D Slicer, ITK-SNAP) and was implemented first. It was rejected due to a critical API difference:

| Method | Spacing API | Result on This Dataset |
|--------|------------|----------------------|
| VTK FlyingEdges3D | `SetSpacing(sx, sy, sz)` — X first | ❌ pkl spacing `(sz=5.0, sy=0.756, sx=0.756)` read as `sx=5.0`, stretching X axis 6.6× → 2560mm pancake |
| scikit-image marching_cubes | `spacing=(sz, sy, sx)` — Z first = array order | ✅ Correct 205mm pelvis |

### Adaptive HU Threshold vs Fixed Threshold

A hardcoded 300 HU would work on a B60f bone-kernel scan (peak ~700 HU) but miss most bone on a B30f soft-tissue scan (peak ~233 HU). `detect_bone_peak()` histograms the 200–1200 HU window on every run and sets `HU_MIN` automatically per scan.

---

## Approaches Tried — What Failed and Why

| Approach | Problem | Lesson Learned |
|----------|---------|---------------|
| GMM HU calibration (4-component Gaussian Mixture Model) | RT planning scans in CT-Lymph-Nodes had bone peak at −52 HU. GMM output was meaningless. | Fixed 300–1900 HU is standard and sufficient for verified diagnostic CT. |
| UID prefix filtering (1.3.6.1.4.1.14519.5) | CT-Lymph-Nodes uses 61.7.xxx UIDs — filter blocked all 176 series. | Do not filter by UID prefix across collections. Use `Modality` tag instead. |
| VTK FlyingEdges3D | Spacing axes swapped. `SetSpacing(sx,sy,sz)` read `sz=5.0` as `sx` → 2560mm pancake. | Use scikit-image `marching_cubes(spacing=(sz,sy,sx))` — matches numpy axis order. |
| `scipy.ndimage.zoom` resampling | Same axis-order confusion as VTK — zoomed X by 6.6× instead of Z. | Resampling unnecessary. Pass spacing directly to `marching_cubes()`. |

---

## Clinical Validation

The pipeline runs four checks on every execution, responding to concerns raised in the orthopaedic consultation:

| Check | Concern | Pipeline Response |
|-------|---------|------------------|
| 1 — Cartilage HU overlap | CT cannot reliably distinguish cartilage (100–400 HU) from bone (PMC3445147) | Threshold auto-adapted above cartilage zone; no cartilage measurement made; sub-voxel fragments removed by CCA |
| 2 — Spatial shell thickness | A 5mm shell would inflate into cartilage space | `ball(2)` dilation is for mesh connectivity only — no spatial shell or cartilage estimate produced |
| 3 — Downsampling | Downsampling affects alpha angle and femoral head measurements | No downsampling — full resolution (41×512×512) throughout |
| 4 — Adaptive calibration | Different scanners need automatic threshold setting | `detect_bone_peak()` runs per execution, auto-sets `HU_MIN` from scan histogram |

Results saved to `output/clinical_checks.json` on every run.

---

## Results

| Metric | Value | Interpretation |
|--------|-------|---------------|
| Bone voxels identified | 198,776 | 1.8% of total volume — anatomically realistic for pelvic bone in a 41-slice CT |
| Connected components retained | 5 | Pelvis L+R, sacrum, femoral head L+R |
| STL file size | ~16 MB | Binary STL |
| Bounding box | Z=205mm \| Y=387mm \| X=387mm | Anatomically correct — covers iliac crest to proximal femur |
| STL format | Binary STL | Compatible with Windows 3D Viewer, MeshLab, Blender, clinical PACS |
| Clinical checks | 4 checks run per execution | Results in `output/clinical_checks.json` |

### Bilateral Symmetry Validation

The connected component analysis provides a built-in sanity check — left and right pelvic bones should be nearly equal in voxel count:

- Left pelvis: **110,142 voxels**
- Right pelvis: **95,932 voxels**
- Symmetry ratio: **0.871** — mild asymmetry consistent with asymmetric field of view at scan boundaries ✅

---

## Known Limitations and Future Work

| Limitation | Impact | Mitigation Applied |
|------------|--------|-------------------|
| 5mm slice thickness | Thin bone walls < 5mm may be missed between slices | `ball(2)` dilation bridges gaps up to 10mm in Z |
| No pelvic incidence angle | Requires landmark detection (ASIS points) — not yet implemented | Framework designed; requires femoral head geometry to complete |
| No physical scale in STL | Clinician cannot assess bone dimensions without external reference | Bounding box printed on export. Future: embed ruler geometry in STL coordinate space |
| Cartilage not segmented | Sub-voxel at 5mm spacing; standard CT HU overlap prevents reliable detection | Disabled by default. Auto-activates on CTA dataset. Documented with PMC3445147. |

### Future Work

- Add VHP Abdomen dataset to `load_combined_series()` — brings acetabulum and femoral head into field of view, enabling CE angle and neck-shaft angle calculations
- Implement bone separation using I-STAR atlas STL bounding volumes → output `pelvis_left.stl`, `pelvis_right.stl`, `sacrum.stl`
- Pelvic reference plane auto-fitting: detect ASIS landmarks from mesh geometry (replicating Figure 4d from Han et al. 2019)
- Embed millimetre-scale ruler geometry in STL coordinate space for direct clinical measurement
- Dice coefficient validation against I-STAR atlas STL reference segmentations

---

## Dependencies

```
pydicom>=2.4.0
numpy>=1.26.0,<2.0
scipy>=1.11.0
scikit-image>=0.21.0
matplotlib>=3.7.0
requests>=2.31.0
trimesh
gdown
```

Install all at once:
```powershell
pip install -r requirements.txt
```

---

## References

- Han, R. et al. (2019). Atlas-based automatic planning and 3D X-ray-to-CT image registration for standard pelvic surgery. *Physics in Medicine and Biology*, 64(9). [doi:10.1088/1361-6560/ab1456](https://doi.org/10.1088/1361-6560/ab1456)
- Fox, A.J.S., Bedi, A., Rodeo, S.A. (2009). The basic science of articular cartilage. *Sports Health*, 1(6), 461–468. [PMC3445147](https://pmc.ncbi.nlm.nih.gov/articles/PMC3445147/)
- Lorensen, W.E., Cline, H.E. (1987). Marching Cubes: A high resolution 3D surface construction algorithm. *ACM SIGGRAPH*, 21(4), 163–169.
- The Cancer Imaging Archive (TCIA): [cancerimagingarchive.net](https://www.cancerimagingarchive.net/)
- I-STAR PelvisAtlas: [github.com/I-STAR/PelvisAtlas](https://github.com/I-STAR/PelvisAtlas)
- scikit-image marching cubes: [scikit-image.org](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes)
- DICOM Standard — PS3.3 Information Object Definitions: [dicomstandard.org](https://www.dicomstandard.org/)
