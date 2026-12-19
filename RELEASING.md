# Publishing a Parakeet release

Follow the [release gates](AGENTS.md#3-documentation-naming-and-release-gates)
and [GCP benchmark procedure](benchmarks/README.md#release-benchmarks-on-google-cloud)
first. A release includes GitHub, PyPI and the deployed documentation.

1. In a clean checkout of the tagged commit, run `uv build --out-dir dist`.
   Test the wheel and source distribution in fresh environments. Attach those
   exact files to the GitHub release with the benchmark archive and checksums.
2. Use the GitHub CLI and your local Twine credentials for PyPI. Run this from
   the same checkout with the same files.

   ```bash
   uv run --no-project --isolated --with twine --with packaging python -m tools.publish_pypi --upload-from dist
   ```

   The command matches the package version to the latest GitHub release,
   checks the local files against GitHub, uploads missing files and compares
   both published SHA-256 digests. If interrupted, rerun with the same files.
   For read-only verification, run `python -m tools.publish_pypi`.
3. Wait for the command to verify an unpinned install from public PyPI, check
   dependencies and import the new version in a temporary environment. If the
   index is still updating, retry with `python -m tools.publish_pypi`.
4. Verify the [live docs](https://rubinsteyn.com/parakeet/) show the new
   version and benchmark results. Include the PyPI and GitHub links and GCP
   costs in the release report. If a step fails, report what remains unpublished.
