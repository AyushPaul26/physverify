# Packaging drafts

Files for listings outside PyPI.

- `conda-forge/recipe.yaml`: a recipe for a pull request to conda-forge/staged-recipes (v1 recipe format).
  Check it with `rattler-build build -r recipe.yaml` first. Update `version` and `sha256` from PyPI for each release.

The GitHub Marketplace listing for `action.yml` is made on the release page: edit a release, tick
"Publish this Action to the GitHub Marketplace" and accept the agreement.
