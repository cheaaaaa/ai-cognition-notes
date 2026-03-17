# Third-Party Notices

## Scope

This repository contains both:

- repository-authored notes and scaffolding files
- copied source snapshots from upstream `transformers` model implementations

Repository-authored docs and scaffolding are `MIT` unless otherwise noted.

Copied upstream source snapshots retain their original file headers, copyright
notices, and license terms. They are not relicensed by the root `MIT` license
of this repository.

## License Treatment Table

| Path prefix | Origin | License treatment |
| --- | --- | --- |
| `models/transformers/longcat_flash/*.py` | Copied snapshot from Hugging Face `transformers` model implementation | Governed by the license indicated in each file header; original notices retained |
| `models/transformers/deepseek_v3/*.py` | Copied snapshot from Hugging Face `transformers` model implementation | Governed by the license indicated in each file header; original notices retained |
| `*.md`, `README.md`, `notes/README.md` | Repository-authored documentation and scaffolding | MIT unless otherwise noted |

## Notes

- The Python source files included under `models/transformers/` are mirrored to
  preserve source context and keep relative links in the reading notes working.
- The presence of those files in this repository does not change their original
  license obligations.
- If you reuse copied upstream source snapshots, review the license notice in
  each copied file directly.
