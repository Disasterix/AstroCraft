# Feature naming

PhotoCraft names its own raw-processing workspace **RAW Develop**, the adjustment **RAW Develop Filter**, and its raw preferences **RAW Defaults**. All 34 shipped non-English catalogs use the new keys and localized labels.

## Astro filters

Filter › Astro holds PhotoCraft's own astrophotography tools. Each name describes what the tool does; none uses another astro application's product or process name.

| Menu label | Command id | What it does |
|---|---|---|
| Remove Green Cast… | `filter.astro.removeColorCast` | Caps green (or, with `color: magenta`, lifts it against a magenta cast) at a level built from red and blue |
| Synthetic Green… | `filter.astro.syntheticGreen` | Rebuilds green from Hα and OIII in a two-line narrowband image, optionally toward an SHO-like look. Methods: linear, geometric, adaptive, and Hα-modulated (for stretched data: Hα darkens or lightens the OIII around a pivot, and faint red and blue borrow a little of the other line) |
| Pixel Expression… | `filter.astro.pixelExpression` | Computes each channel from a formula of the pixel, its position and image statistics |
| Remove Background Gradient… | `filter.astro.backgroundExtraction` | Models the sky background as a smooth surface and subtracts or divides it out; Show sample cells; Remove cells by clicking (Alt-click restores); Restore All; from the CLI, sample areas that avoid the selection, use only the selection, or are listed |
| Stretch… | `filter.astro.stretch` | Stretches linear data: automatic (median and spread), midtones, or colour-preserving arcsinh |
| Deconvolution… | `filter.astro.deconvolution` | Sharpens linear data by Richardson–Lucy deconvolution with a star size measured from the image (or given), with noise damping, deringing and background protection. The Learned method runs a trained network instead, which sharpens soft and misshapen stars where it finds them |
| Noise Reduction… | `filter.astro.noiseReduction` | Removes noise by multiscale wavelet thresholding, measuring the noise from the image; luminance and colour noise apart. The Learned method runs a trained network instead |
| Install Noise Model… | `filter.astro.installNoiseModel` | Installs the model file that Noise Reduction's Learned method runs |
| Install Deconvolution Model… | `filter.astro.installDeconvolutionModel` | Installs the model file that Deconvolution's Learned method runs |

## Infrared filters

Filter › Infrared holds PhotoCraft's own infrared-photography tools, named for what they do.

| Menu label | Command id | What it does |
|---|---|---|
| Swap Channels… | `filter.infrared.swapChannels` | Routes any source channel to each output channel (red↔blue by default), optionally keeping each pixel's luminance. Quick swaps: Red ↔ Blue, IRG (colour infrared), Green ↔ Blue. "IRG" is the generic name of the colour-infrared layer order, not a product name |
| Infrared White Balance… | `filter.infrared.whiteBalance` | Neutralizes the cast of an infrared capture, measured from its brightest areas, the whole image or a point |
| Infrared False Colour… | `filter.infrared.falseColor` | For full-spectrum captures behind a blue-blocking filter: infrared becomes red and the visible channels, minus infrared, become green and blue |

## Stacking

| Menu label | Command id | What it does |
|---|---|---|
| Stack Frames… | `file.astro.stack` | Aligns many frames of one target by their stars and combines them (average or median, with normalization, weights and outlier rejection) into a new 32-bit document, one layer per filter; camera raws are read as linear sensor data; Calibration group: Bias frames, Dark frames, Flat frames |

"HOO" and "SHO" are the astronomy community's generic names for narrowband channel mappings (hydrogen-alpha, oxygen III, sulphur II), not product names.

## Compatibility boundary

The `filter.cameraRaw` command, raw preference IDs, Rust type names and serialized settings remain stable. Existing documents retain their own saved filter names. New filters get the neutral display name.

Adobe Camera Raw PSD/action descriptor class names, XMP namespaces and the settings-file compatibility descriptions are unchanged. Import/export mapping code and attribution are unchanged.

A Photoshop action's step name is stored in the action file, so a saved Camera Raw step keeps Photoshop's "Camera Raw Filter" wording and a loaded action round-trips unchanged. Only PhotoCraft's own step labels, menus and windows say RAW Develop Filter.

## Validation before readiness

Review menu and dialog layout in the supported interfaces, run the engine/UI tests and the existing PSD/action/XMP round-trip tests, and complete the normal platform gates. This is a feature naming change, not a legal determination.

The catalog cleanup removes 136 dormant rows for branded composer labels, PDF presets, old Photoshop defaults and the unused raw-opening label. No active non-localization call sites use those keys. Current PhotoCraft defaults and required compatibility descriptions remain intact. Regression guards cover production Rust display literals and catalog keys; explicit exceptions document interchange descriptions and identifiers.
