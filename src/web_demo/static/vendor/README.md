# Vendored DOCX preview dependencies

Downloaded from the official npm registry; no CDN or external requests at runtime.

- `docx-preview` 0.4.1, Apache-2.0, https://github.com/VolodymyrBaydalka/docxjs
  npm tarball SHA-1: `257f03a118fef747d35967a0b79cc4ea98605bf4`.
- `jszip` 3.10.1, MIT (selected license), https://github.com/Stuk/jszip
  npm tarball SHA-1: `34aee70eb18ea1faec2f589208a157d1feb091c2`.

License texts are included alongside the distributions. Package integrity is also
covered by the repository SHA-256 manifest. DOCX rendering occurs in a sandboxed
opaque-origin iframe, with network requests, external images, links and altChunk
HTML disabled. Rendering approximates Word layout; it does not modify or OCR DOCX.
