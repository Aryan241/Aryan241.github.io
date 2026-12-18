---
layout: archive
title: "Research & Projects"
permalink: /research/
author_profile: true
---

A major chunk of my work currently revolves around 3D Computer Vision, particularly 3D Gaussian Splatting (3DGS). I'm interested in understanding how these representations work, what information they encode and how we can make them more efficient, reliable and privacy-aware.

I currently pursue my research as a member of the Research AI subsystem at [Project MANAS](https://projectmanas.in/).

## Research

### Privacy Auditing in 3D Gaussian Splatting

*PyTorch · 3D Gaussian Splatting*

If you remove a sensitive piece of information from a reconstructed 3D scene, is it actually gone?

This is a question I've been exploring lately. While editing a 3DGS scene might make a particular detail disappear from its rendered views, the underlying Gaussian parameters could still retain information about it. This becomes particularly interesting when the scene file itself is shared.

I experimented with different editing strategies across synthetic and real-world captures to investigate how much of the supposedly removed information could be recovered.

On the synthetic benchmark, fine-tuning and opacity resets allowed **81–94% of the hidden bits** to be recovered. Spatial rebuilding brought this down to **45–55%**, comparable to a model retrained from scratch on clean data, with random guessing at 50%.

### Object Landmark Correction for 3DGS SLAM

*PyTorch · OpenCV · SLAM*

Can we use objects within a reconstructed environment as reliable landmarks to correct a camera's estimated trajectory?

My work involved lifting 2D segmentation masks into 3D Gaussian maps and developing depth-consistency and multi-view verification checks to filter out unreliable Gaussians before using these objects as landmarks.

On a densely sampled sequence, we were able to reduce trajectory error from **0.319 m to 0.144 m**. Interestingly, the same approach degraded performance when frames were sampled more sparsely, highlighting the sensitivity of landmark-based correction to frame coverage.

## Projects

### Clean-Splat — Training-Free Multi-View Object Extraction for 3DGS

*OpenSplat · SAM 2.1 · Grounding DINO* · [GitHub](https://github.com/Aryan241/Clean-Splate)

Say you've reconstructed an entire scene using Gaussian Splatting, but all you really care about is that one particular object in it. Do you really need to go through the entire training process again?

Clean-Splat is my attempt at solving this. Given a text prompt and an already trained Gaussian scene, it isolates the object of interest while pruning away the background and unwanted floaters.

The pipeline uses Grounding DINO for text-prompted detection, SAM 2.1 for mask propagation across views, followed by a multi-view voting mechanism to decide which Gaussians to retain.

Across all 12 scenes in the Nerfbusters dataset, Clean-Splat:

- Reduced scene file sizes by **45.6–94.1%**.
- Improved masked PSNR in **11 out of 12 scenes** on sampled training views.
- Pruned each scene in **1.5–17.2 seconds**, without any additional training.

### Heimdall — Single-View Aerial Height Estimation & 3D Reconstruction

*PyTorch · Depth Anything V2 · Next.js · Three.js* · [GitHub](https://github.com/Aryan241/Heimdall)

How much of the third dimension can we recover from a single aerial image?

Built as part of a team project for Smart India Hackathon 2026, Heimdall explores the problem of estimating metric heights and reconstructing 3D environments from aerial imagery.

I designed and trained a 1.72M-parameter multi-scale DPT decoder on top of a frozen Depth Anything V2 backbone, using 16,004 image tiles from the GAMUS and Dutch AHN LiDAR datasets.

The model achieved:

- **4.74 m RMSE** on 703 held-out GAMUS tiles, against an 8.59 m baseline.
- **5.32 m RMSE** across eight held-out Dutch LiDAR sites, against an 8.37 m baseline.

I also worked on integrating Copernicus DEM data, ground control point calibration and textured 3D mesh generation into an interactive Next.js and Three.js viewer.
