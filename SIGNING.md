# Windows releases

Windows releases are currently **unsigned**. The app and installers work, and automatic updates work, but Windows may show an “Unknown Publisher” warning when a user runs them. Releases do not need Azure secrets or any signing login.

## Publish a release

1. Change `version` in `package.json`.
2. Commit and push the change to `main`.
3. Create and push a matching tag, for example `v0.2.0`.

The **Publish Windows Release** GitHub Actions workflow runs the tests, builds the app, and publishes the unsigned release with the update files (`latest.yml` and the installer blockmap). The app checks GitHub Releases for newer versions.

For a local unsigned test build, run:

```sh
npm run package:win
```

To publish from a local machine, set `GH_TOKEN` to a GitHub token with repository write access, then run:

```sh
npm run publish:win
```
