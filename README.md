<h1 align="center">AstroCraft</h1>

<p align="center">
  <b>An image editor for astrophotography and infrared photography, in pure Rust.</b><br>
  AstroCraft is a modified version of <a href="https://github.com/storytold/photocraft">PhotoCraft</a> by the ArtCraft team,<br>
  with tools for narrowband nebulae, light-polluted skies and infrared landscapes added on top.
</p>

<p align="center">
  <img alt="100% Rust" src="https://img.shields.io/badge/100%25-Rust-b7410e?style=flat-square&logo=rust">
  <img alt="License: MIT OR Apache-2.0" src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-3a3a3a?style=flat-square">
  <img alt="Status: experimental" src="https://img.shields.io/badge/status-experimental-d69e2e?style=flat-square">
</p>

AstroCraft keeps everything PhotoCraft does (layers, masks, adjustment layers, smart filters, PSD files, 8/16/32-bit documents, a CLI and an MCP server) and adds frame stacking (**File › Astro › Stack Frames**) and two filter menus: **Filter › Astro** and **Filter › Infrared**. Every new filter works on a selection, as a smart filter on a smart object, with Last Filter, as one undo step, and headless from the command line.

> [!NOTE]
> AstroCraft is an independent fork. It is not made, sponsored or endorsed by the ArtCraft team. Questions and bugs about the astro and infrared tools belong in [this repository's issues](https://github.com/Disasterix/AstroCraft/issues), not upstream.

## Filter › Astro

| Tool | What it does |
|---|---|
| **Remove Green Cast…** | Caps green at a level built from red and blue (average, maximum or minimum neutral, or an additive or maximum mask), with an amount and optional lightness preservation. Set it to magenta to remove a magenta cast instead, for example from stars in a narrowband image. |
| **Synthetic Green…** | Rebuilds green for two-line (HOO) narrowband images, with Hα in red and OIII in green and blue. There are four blends: linear, geometric, adaptive, and **Hα-modulated**. Hα-modulated is meant for stretched data: Hα darkens or lightens the OIII around a pivot, and faint red and blue borrow a little of the other line, with smooth transitions. The **SHO-like** palette also pulls green toward neutral, so Hα regions go gold and OIII regions go teal. |
| **Pixel Expression…** | Computes each channel from a formula: `r g b`, luminance `l`, the position `x y`, `iif`, `mix`, `smoothstep`, `mtf`, and image statistics (`median(v)`, `mad(r)`, …). For example, `iif(r>0.5, 1-(1-b)*(1-(r-0.5)), b*(r+0.5))`. |
| **Remove Background Gradient…** | Models the sky background from a grid of samples, rejecting stars and nebulae, as a polynomial (degree 1–4) or a smooth surface. It subtracts the model (light pollution) or divides it out (vignetting), optionally neutralizes the background colour, and can output the model itself. While the dialog is open, the canvas shows the cells it samples. Click or drag over cells to leave them out, for example over a faint nebula or a stacking edge. Alt-click brings a cell back, and **Restore All** brings them all back. Black borders left by stacking are never sampled. Either way the whole layer is corrected. From the CLI, `sampleAreas` `avoid` or `only` uses the selection, or `areas` gives `[x, y, w, h]` fractions of the canvas. |
| **Stretch…** | Stretches linear data: **automatic** (from the median and spread, linked or per channel), **midtones** (black, white and midtones points), or colour-preserving **arcsinh**, which keeps star colour. |
| **Deconvolution…** | Sharpens linear data by Richardson–Lucy deconvolution. The star size (FWHM) is measured automatically from unclipped, isolated stars, or set by hand. A total variation term damps noise, deringing stops dark halos around bright stars, the sky background is protected, and by default only luminance is deconvolved, so colours stay. The **Learned** method runs a trained network instead of Richardson–Lucy. It needs no star size: it judges the blur where it looks, so it can also round off stars that are elongated or comet-shaped in one part of the frame only, such as the corners of a poorly flattened field. Install its model file first with **Install Deconvolution Model…**. |
| **Noise Reduction…** | Multiscale wavelet noise reduction. The noise level is measured from the image itself, then each scale's coefficients are shrunk by a chosen number of noise sigmas. Luminance and colour noise have separate amounts. Works on linear or stretched data. The **Learned** method runs a trained network instead, on linear data, one colour channel at a time, on the GPU when there is one. Install its model file first with **Install Noise Model…**. |

These are classical algorithms, not machine-learning models, with two exceptions: the optional **Learned** methods of Noise Reduction and Deconvolution. The classical filters don't invent detail. The Learned methods are trained networks, but predictive ones, not generative ones. They are not diffusion models or image generators: they don't paint new content from a prompt or from random noise. Each estimates every pixel's value from the pixels around it, as a filter does. The noise model learned how from pairs of short and deep exposures of real skies, and removes more noise than the wavelet method. The deconvolution model learned from sharp images and copies of them blurred the way real optics blur stars. Because they estimate what lies under the noise or the blur, they can still smooth away or invent faint detail. Compare the result with the original before trusting faint structure. All of them, the Learned methods included, give the same result for the same input (on the GPU and the CPU, the Learned methods' results differ only by float rounding).

## File › Astro › Stack Frames

Aligns and stacks the frames of one target into a new 32-bit document. Pick the frames (a list or a folder) in the dialog; the stack runs in the background with its progress in the status bar, and can be cancelled. The same command runs from the CLI and scripts.

- **Camera raws:** read as linear sensor data, not developed. Each 2×2 Bayer cell becomes one RGB pixel, so the result is half the sensor's width and height. The black level is removed, and no white balance, colour matrix or tone curve is applied, so the frames add up as light does. Date, exposure, ISO and camera come from the EXIF data.
- **Calibration:** bias, dark and flat frames, each given as a folder, a list or one master file. Several frames are combined into a master with winsorized sigma clipping. Each light is corrected as (light − dark) / flat; when there are no darks, the bias is subtracted instead. Flats have the bias removed, are matched in level and are normalized to 1, so the result keeps the lights' level. Calibration frames must come from the same camera and orientation as the lights; if they don't, the stack stops and says why.
- **Alignment:** each frame's stars are matched to the reference frame's by star triangles, then a similarity, affine (default) or projective transform is fitted. The reference is the best frame, or the one you name. Frames that don't align are reported and left out.
- **Grouping:** frames are grouped by their FITS `FILTER` card, one layer per filter, all lined up with each other. Nights (`DATE-OBS`) can be stacked together or separately.
- **Selection:** keep only the best share of each group, scored by star count, star size (FWHM) and noise. You can also stack only the odd or even frames by time, which gives two independent stacks of the same sky.
- **Integration:** average or median, with scaled, additive or multiplicative normalization, and noise, quality or equal weights. Outlier rejection is winsorized sigma, sigma, linear fit, percentile or min/max, with separate low and high limits.
- **Resampling and output:** Lanczos-3 (default), bicubic, bilinear or nearest interpolation, with a clamp against ringing. The output frame covers the reference, the union of all frames (a mosaic), or only their overlap. Optional hidden layers show the rejected share and the frame coverage.

Frames are processed one at a time through temporary files, so hundreds of full-size subframes fit in ordinary memory.

A typical HOO workflow:

1. Stack the subframes with Stack Frames, or open a stacked image as a 32-bit TIFF or FITS file.
2. Run Remove Background Gradient.
3. Run Deconvolution, while the data is still linear.
4. Run Noise Reduction.
5. Run Stretch.
6. Run Synthetic Green (Hα-modulated, optionally SHO-like).
7. Run Remove Green Cast, or Remove Magenta Cast on the stars.

## Filter › Infrared

| Tool | What it does |
|---|---|
| **Infrared White Balance…** | Removes the strong cast of an infrared capture, which in-camera white balance often can't reach. It measures the brightest areas (usually foliage), the whole image, or a point. Clipped pixels are ignored. |
| **Swap Channels…** | Sends any source channel to each output channel, with an amount setting and an option to keep each pixel's brightness. The default red↔blue swap turns a false-colour infrared sky blue. Quick-swap buttons set the usual ones in one click: **Red ↔ Blue**, **IRG** (the colour-infrared film look: infrared to red, red to green, green to blue) and **Green ↔ Blue**. |
| **Infrared False Colour…** | For full-spectrum cameras behind a blue-blocking filter. Infrared becomes red, and the visible channels, minus the infrared, become green and blue, so foliage turns red like colour-infrared film. |

A typical colour-infrared workflow is Infrared White Balance, then Swap Channels, then a Hue/Saturation or Curves adjustment layer. For black-and-white infrared, use Channel Mixer with Monochrome checked.

## From the command line

Every tool is an engine command, so batches and scripts can use them too:

```sh
# Stack a folder of FITS subframes: one layer per filter, the best 90 % of each.
# The stack opens as a new document; --new only gives `run` a document to start from.
photocraft-cli run --new '{"width":8,"height":8}' \
  --cmd file.astro.stack --params '{"folder":"lights/","keepPercent":90,"rejection":"winsorized","coverageMap":true}' \
  --out stacked.psd   # PSD keeps a layer per filter; TIFF and FITS keep only the top one

# HOO: flatten the sky, stretch, rebuild green toward an SHO-like palette
photocraft-cli run nebula_hoo.tif \
  --cmd filter.astro.backgroundExtraction --params '{"gridSize":16,"degree":2}' \
  --cmd filter.astro.deconvolution        --params '{"psf":"auto","iterations":20}' \
  --cmd filter.astro.noiseReduction       --params '{"amount":0.8,"threshold":3}' \
  --cmd filter.astro.stretch              --params '{"method":"auto"}' \
  --cmd filter.astro.syntheticGreen       --params '{"method":"haModulated","palette":"shoLike"}' \
  --out nebula_sho.tif

# Infrared: white balance on the foliage, then swap red and blue
photocraft-cli run ir_landscape.tif \
  --cmd filter.infrared.whiteBalance --params '{"method":"brightest","percent":5}' \
  --cmd filter.infrared.swapChannels --params '{}' \
  --out ir_landscape_blue_sky.tif
```

Run `photocraft-cli` with `--help` for every option. The parameter schema of each command is listed in the command list that the CLI and the MCP server expose.

## Inherited from PhotoCraft

Everything else is PhotoCraft's: layers, masks, adjustment layers, smart objects, colour management, PSD/TIFF/FITS and many more formats. See the [upstream README](https://github.com/storytold/photocraft#readme) for the full list.

<h4>🧰 70 tools</h4>
Move · Artboard · Rectangular and Elliptical Marquee · Single Row Marquee · Single Column Marquee · Lasso · Polygonal Lasso · Magnetic Lasso · Object Selection · Quick Selection · Magic Wand · Crop · Perspective Crop · Slice · Slice Select · Frame · Eyedropper · Color Sampler · Ruler · Note · Count · Remove · Spot Healing Brush · Healing Brush · Patch · Content-Aware Move · Red Eye · Brush · Pencil · Mixer Brush · Color Replacement · Clone Stamp · Pattern Stamp · History Brush · Art History Brush · Eraser · Background Eraser · Magic Eraser · Gradient · Paint Bucket · Blur · Sharpen · Smudge · Adjustment Brush · Dodge · Burn · Sponge · Pen · Freeform Pen · Curvature Pen · Add Anchor Point · Delete Anchor Point · Convert Point · Horizontal and Vertical Type · Horizontal and Vertical Type Mask · Path Selection · Direct Selection · Rectangle · Ellipse · Triangle · Polygon · Star · Line · Custom Shape · Hand · Rotate View · Zoom

## Build and run

```sh
git clone https://github.com/Disasterix/AstroCraft
cd AstroCraft
cargo run --release -p photocraft -- image.tif   # the desktop app
cargo build --release -p photocraft-cli          # the command-line tool
cargo test -p photocraft-algo -p photocraft-engine-core
```

The binaries keep PhotoCraft's names (`photocraft`, `photocraft-cli`) and the window title still says PhotoCraft. The first release build takes a while; later builds are much faster. Optional Japanese UI fonts come from [craft-fonts](https://github.com/storytold/craft-fonts) (see PhotoCraft's [`docs/development.md`](docs/development.md)).

There are no AstroCraft installers yet. Build from source.

## Keeping up with PhotoCraft

`upstream` points at PhotoCraft and `origin` at this fork. The astro and infrared work lives on its own commits, so it can be rebased onto new PhotoCraft releases:

```sh
git fetch upstream
git rebase upstream/main
```

PhotoCraft's own documentation (architecture, formats, automation, contributing) is in [`docs/`](docs/) and the [book](book/), and its full feature list is in the [PhotoCraft README](https://github.com/storytold/photocraft#readme). [`AGENTS.md`](AGENTS.md) has the rules for working in this codebase, and [`docs/feature-names.md`](docs/feature-names.md) lists the new filter names and command ids.

## Status

These tools are new and have been tested on synthetic images, not yet on many real stacks or infrared captures. Expect to tune their defaults. PhotoCraft itself is an early-alpha editor. See its [roadmap](ROADMAP.md).

## License and credits

AstroCraft, like PhotoCraft, is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. PhotoCraft is Copyright (c) 2026 ArtCraft Team and the PhotoCraft contributors. Required notices are in [NOTICE](NOTICE), and bundled assets and their licenses are listed in [ATTRIBUTION.md](ATTRIBUTION.md).

As PhotoCraft's brand terms require of modified versions, AstroCraft does not include the ArtCraft name, wordmark or logos.

<sub>Adobe and Photoshop are trademarks or registered trademarks of Adobe Inc. AstroCraft is not affiliated with, sponsored by or endorsed by Adobe Inc. "HOO" and "SHO" are the astronomy community's generic names for narrowband channel mappings.</sub>
