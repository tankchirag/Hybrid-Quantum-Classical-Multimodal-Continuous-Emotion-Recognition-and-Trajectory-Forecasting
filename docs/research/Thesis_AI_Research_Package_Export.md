# Thesis AI research and source export

The compact export supplements the original Markdown-only thesis archive. Start with MASTER_INDEX.md inside the new ZIP, then use the pipeline, architecture and scientific-status guides. Source and configuration files are complete tracked UTF-8 bytes embedded in individual Markdown documents. Original paths and SHA-256 values accompany each listing. Historical reports are included without editing their contents. Existing references in those reports may lead to Git or HPC artifacts outside the bundle.

## Reproduce from the integrated revision

Run from the shared integration checkout. Supply the previous verified thesis Markdown ZIP and an empty destination directory.

```bash
python tools/export_thesis_ai_package.py \
  --commit "$(git rev-parse integration/shared-framework)" \
  --previous "$prior_archive" --destination "$empty_export_directory"
```

The previous archive’s internal manifest and every document hash are verified first. Export stops if a previous Markdown document is missing or changed. The new archive and adjacent JSON receipt use exclusive creation. The receipt contains both original-source and generated member hashes, paths, sizes, prior verification, omitted source paths and counts for excluded artifacts. ZIP member order and timestamps are fixed. The same commit and prior document set give byte-identical archive content in the same compression environment. Text is limited to 4 MiB uncompressed. The exporter fails above the cap so maintainers can review selection without truncating code.

The editable allowlist is tools/thesis_ai_package/sources.json. Templates alongside it provide focused entry points. Add a path only after reviewing its purpose and content. The exporter reads regular Git blobs, rejects suspicious credentials and user-specific absolute paths in selected code/configuration, and never opens data through symlinks. Review newly allowlisted material manually because pattern checks are incomplete. Host-specific OMG configurations, job scripts, datasets, recordings, outputs and model weights belong in the repository or persistent HPC storage. Portable configurations and the original scientific notes remain available inside the package.

The tests cover path safety, symlinks, sensitive fixtures, source byte preservation, fences, generated links and extraction. Set THESIS_AI_PREVIOUS_ARCHIVE to run the committed-inventory regression with the prior archive. Historic Markdown links are preserved, and all generated indexes resolve against the archive itself.
