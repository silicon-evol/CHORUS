# Third-Party Notices

- third_party/slime: patched Slime snapshot; [Apache-2.0 text](licenses/Slime-Apache-2.0.txt) and upstream
  attribution retained in that repository. This is a project-maintained
  snapshot, not a claim of an unmodified upstream commit.
- third_party/llm4cov: llm4cov source snapshot with its original
  [MIT license](licenses/llm4cov-MIT.txt).
- SGLang: pinned by the runtime base image; project scoring patches remain
  under third_party/slime/docker/patch/llm4cov.
- CUDA, PyTorch, Megatron and other packages retain their own licenses.
- Commercial EDA and its licenses are not distributed.

CHORUS-specific additions are licensed under [Apache-2.0](LICENSE), as recorded
in [NOTICE](NOTICE). This does not replace upstream licenses or remove their
copyright and attribution requirements. All dependency repositories must be
made accessible to intended users before any public release.

Model weights and datasets retain their own licenses and access terms; the
CHORUS code license does not grant redistribution rights to those assets.

The policy objective and OPD helpers in src/chorus/backends and src/chorus/opd.py
were extracted from the project-maintained Slime integration. Preserve the
applicable upstream license and attribution when redistributing these files;
relocation does not change their provenance.
