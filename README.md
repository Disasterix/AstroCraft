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

AstroCraft keeps everything PhotoCraft does (layers, masks, adjustment layers, smart filters, PSD files, 8/16/32-bit documents, a CLI and an MCP server) and adds two filter menus: **Filter › Astro** and **Filter › Infrared**. Every new tool works on a selection, as a smart filter on a smart object, with Last Filter, as one undo step, and headless from the command line.

> [!NOTE]
> AstroCraft is an independent fork. It is not made, sponsored or endorsed by the ArtCraft team. Questions and bugs about the astro and infrared tools belong in [this repository's issues](https://github.com/Disasterix/AstroCraft/issues), not upstream.

## Filter › Astro

| Tool | What it does |
|---|---|
| **Remove Green Cast…** | Caps green at a level built from red and blue (average, maximum or minimum neutral, or an additive or maximum mask), with an amount and optional lightness preservation. Set it to magenta to remove a magenta cast instead, for example from stars in a narrowband image. |
| **Synthetic Green…** | Rebuilds green for two-line (HOO) narrowband images, with Hα in red and OIII in green and blue. There are four blends: linear, geometric, adaptive, and **Hα-modulated**. Hα-modulated is meant for stretched data: Hα darkens or lightens the OIII around a pivot, and faint red and blue borrow a little of the other line, with smooth transitions. The **SHO-like** palette also pulls green toward neutral, so Hα regions go gold and OIII regions go teal. |
| **Pixel Expression…** | Computes each channel from a formula: `r g b`, luminance `l`, the position `x y`, `iif`, `mix`, `smoothstep`, `mtf`, and image statistics (`median(v)`, `mad(r)`, …). For example, `iif(r>0.5, 1-(1-b)*(1-(r-0.5)), b*(r+0.5))`. |
| **Remove Background Gradient…** | Models the sky background from a grid of samples, rejecting stars and nebulae, as a polynomial (degree 1–4) or a smooth surface. It subtracts the model (light pollution) or divides it out (vignetting), optionally neutralizes the background colour, and can output the model itself. |
| **Stretch…** | Stretches linear data: **automatic** (from the median and spread, linked or per channel), **midtones** (black, white and midtones points), or colour-preserving **arcsinh**, which keeps star colour. |

A typical HOO workflow:

1. Open the stacked image as a 32-bit TIFF or FITS file.
2. Run Remove Background Gradient.
3. Run Stretch.
4. Run Synthetic Green (Hα-modulated, optionally SHO-like).
5. Run Remove Green Cast, or Remove Magenta Cast on the stars.

## Filter › Infrared

| Tool | What it does |
|---|---|
| **Infrared White Balance…** | Removes the strong cast of an infrared capture, which in-camera white balance often can't reach. It measures the brightest areas (usually foliage), the whole image, or a point. Clipped pixels are ignored. |
| **Swap Channels…** | Sends any source channel to each output channel, with an amount setting and an option to keep each pixel's brightness. The default red↔blue swap turns a false-colour infrared sky blue. |
| **Infrared False Colour…** | For full-spectrum cameras behind a blue-blocking filter. Infrared becomes red, and the visible channels, minus the infrared, become green and blue, so foliage turns red like colour-infrared film. |

A typical colour-infrared workflow is Infrared White Balance, then Swap Channels, then a Hue/Saturation or Curves adjustment layer. For black-and-white infrared, use Channel Mixer with Monochrome checked.

## From the command line

Every tool is an engine command, so batches and scripts can use them too:

```sh
# HOO: flatten the sky, stretch, rebuild green toward an SHO-like palette
photocraft-cli run nebula_hoo.tif \
  --cmd filter.astro.backgroundExtraction --params '{"gridSize":16,"degree":2}' \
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
