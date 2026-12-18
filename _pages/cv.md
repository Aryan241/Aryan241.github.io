---
layout: archive
title: "CV"
permalink: /cv/
author_profile: true
redirect_from:
  - /resume
---

{% include base_path %}

**[Download the full CV (PDF)]({{ base_path }}/files/Aryan_Achary_CV.pdf)**

## Education

**Manipal Institute of Technology (MIT), MAHE** · July 2025–Present<br>
B.Tech. in Computer Science and Engineering · CGPA 8.49/10

Relevant coursework includes Engineering Mathematics (Linear Algebra and Calculus), Discrete Mathematics, Data Structures (C), Object-Oriented Programming (Java), Data Analytics (Statistics and Hypothesis Testing), Data Communication and Computer Networks, and Digital Systems and Computer Organization (Verilog).

## Research experience

**Project MANAS, Research AI** · September 2026–Present<br>
Research AI Member and Machine Learning Mentor · Manipal, India

- Conduct applied research in 3D Gaussian Splatting (3DGS) at MIT Manipal’s official AI and robotics team, focusing on post-training scene pruning, SLAM landmark verification, and privacy auditing of shared 3DGS representations.
- Mentor 30+ junior members in machine learning and computer vision, lead paper discussions, assign coding exercises, and review implementations.

## Research and technical projects

### [Clean-Splat: Training-Free Multi-View Object Extraction for 3DGS](https://github.com/Aryan241/Clean-Splate)

OpenSplat, SAM 2.1, Grounding DINO

- Built a training-free pipeline that isolates a text-prompted object and prunes background and floaters from trained OpenSplat scenes using Grounding DINO, SAM 2.1 video mask propagation, and multi-view Gaussian-centre voting. Pruning took 1.5–17.2 seconds per scene.
- Evaluated all 12 Nerfbusters scenes at a fixed threshold (γ = 0.1), reducing scene file sizes by 45.6–94.1% and improving masked PSNR on sampled training views in 11 of 12 scenes.

### Privacy Auditing in 3D Gaussian Splatting

Research project · PyTorch, 3DGS

- Tested whether redacted visual patterns could still be recovered from shared 3DGS scene files after editing.
- Evaluated synthetic and real captures. On the synthetic benchmark, fine-tuning and opacity-reset edits leaked 81–94% of hidden bits versus 45–55% after spatial rebuilding (clean-retrain control, 50% chance).

### Object Landmark Correction for 3DGS SLAM

Research project · PyTorch, OpenCV

- Developed depth-consistency and multi-view verification checks to filter segmented 3DGS objects before using them as landmarks for camera trajectory correction.
- Reduced trajectory error from 0.319 m to 0.144 m on a dense sequence and documented failure modes where sparser frame coverage degraded correction accuracy.

### [Heimdall: Single-View Aerial Height Estimation and 3D Reconstruction](https://github.com/Aryan241/Heimdall)

PyTorch, Depth Anything V2, Next.js

- Designed and trained a 1.72M-parameter multi-scale DPT decoder head on a frozen Depth Anything V2 (ViT-B) backbone over 16,004 tiles from GAMUS and Dutch AHN LiDAR, using SILog, multi-scale gradient-matching, L1, and height-weighted losses.
- Achieved 4.74 m RMSE (r = 0.78) on 703 held-out GAMUS tiles, compared with an 8.59 m zero-height baseline. Across eight held-out Dutch LiDAR sites, achieved 5.32 m nDSM RMSE (r = 0.67), compared with an 8.37 m flat-ground baseline.
- Integrated Copernicus DEM and GCP calibration, reducing absolute DSM RMSE from 6.11 m to 5.63 m, and added textured GLB mesh export for a Next.js/Three.js viewer.

## Technical skills

- **Languages** · Python, C, Java
- **3D vision and machine learning** · PyTorch, OpenSplat, gsplat, COLMAP, OpenCV, SAM 2.1, Depth Anything V2, NumPy, Rasterio
- **Tools and web** · Git, Linux, LaTeX, React, Next.js, Three.js

## Research interests

3D computer vision, 3D Gaussian Splatting, 3D scene compression and pruning, 3D reconstruction, SLAM, and representation learning.
