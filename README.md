# zentrain-corpus

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zentrain-corpus-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zentrain-corpus-light.svg">
    <img alt="Imazen Support zentrain-corpus spec plate" src="https://www.imazen.io/badges/zentrain-corpus.svg">
  </picture>
</a>

Frozen training corpus for the zen codec MLP/picker stack. Every image used
to fit a zenwebp/zenjpeg/zenavif/zenjxl picker (or analogous tuned head) is
committed here as bytes — no runtime generation, no symlinks into other
repos — so a checkout at any commit reproduces a specific oracle exactly.

Held-out validation lives in a separate sibling tree (`mlp-validate/`)
so the train/validate boundary is enforced at the filesystem level.
**Training tools must refuse to load any path under `mlp-validate/`** —
that's the contract of this repo. Codec-in-the-loop A/B harnesses do
the inverse: they load only `mlp-validate/` and never touch
`mlp-tune/`.

## Layout

```
mlp-tune/
├── cid22-train/          209 photos, 512×512, CC-BY-SA 4.0
├── clic-train/           32  photos, native res, Unsplash
├── clic-1024-train/      32  photos, 1024×1024 Lanczos resized, Unsplash
├── kadid10k/             81  mixed (KADID-10k distortion set), Pixabay
├── gb82-photo/           25  photos, CC0
├── gb82-screen/          10  screenshots, CC0
├── size-dense-renders/   264 photos, log-spaced sizes 32..1536px, CC-BY-SA 4.0
└── synthetic/            60  procedural (gradients/checker/noise/hue), CC0
                         ────
                         713 images, ~313 MB

mlp-tune-fast/            # behavioral-clustered subset of mlp-tune (587 imgs, ~246 MB)
                          # for fast-iteration sweeps. See mlp-tune-fast/README.md.

mlp-validate/
├── cid22-val/            41  photos, 512×512, CC-BY-SA 4.0
├── clic-final-test/      30  photos, native res, Unsplash
└── clic-1024-final-test/ 30  photos, 1024×1024 Lanczos resamples of final-test, Unsplash
                         ────
                         101 images, ~177 MB
```

`manifest.tsv` (training), `manifest-fast.tsv` (fast-iteration subset),
and `validate-manifest.tsv` (held-out) are the canonical indexes —
sha256, group, content class, source label, license, file size,
repo-relative path. All sorted by sha256 for deterministic regeneration.

## Conventions

- All images are PNG, 8-bit sRGB. No EXIF, no ICC profile beyond sRGB.
- Filenames are stable (never renamed after first commit).
- Adding images means adding a new group dir and re-running
  `tools/regenerate_manifest.py`. Don't mix sources within a group.
- Removing images is reserved for license/attribution corrections —
  open an issue first.

## Regeneration

The corpus is committed as bytes; nothing in this repo is regenerated at
training time. The two scripts below exist only for first-time setup or
maintenance:

```bash
# Pre-render the synthetic group (one-shot, deterministic)
python3 tools/render_synthetic.py

# Rebuild manifest.tsv after any group is modified
python3 tools/regenerate_manifest.py
```

`render_synthetic.py` uses fully seeded NumPy RNGs and PIL `optimize=True`
PNG compression, so re-running on a clean checkout produces byte-identical
PNGs (modulo `numpy`/`Pillow` version differences — pin both before any
regeneration).

## Per-codec splits

Stratified train/val/test splits live in `splits/<codec>_<version>.tsv`,
each referencing rows from `manifest.tsv` by sha256. Pickers consume these,
not the raw `mlp-tune/` tree. Splits are produced by codec-specific tools
in `~/work/zen/zenanalyze/zentrain/tools/` and are committed alongside the
trained picker artifact for reproducibility.

## Licensing

Per-image licensing is captured in `manifest.tsv`. Group-level license
files are in each subfolder. Aggregate attribution is in
`LICENSE-AGGREGATE.md`. The CC-BY-SA 4.0 obligation propagates to any
downstream picker artifact trained on this corpus — derivative works
must remain CC-BY-SA 4.0 with attribution to the listed sources.

## License & Support

**Imazen Support:** Tier 4 — Research / Internal · **Semver API:** Research

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] · **zentrain-corpus** |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
