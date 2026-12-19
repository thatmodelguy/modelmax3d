# Windows code signing

Signed releases use **Azure Artifact Signing** (formerly Azure Trusted Signing). Microsoft manages the certificate and signing key, so no USB token or local certificate file is needed. electron-builder signs the app executable, installer, portable exe, and update files.

## Before you start

- Individual developers must be in the United States or Canada. Organizations can use more countries. Check the current list in the [Microsoft quickstart](https://learn.microsoft.com/en-us/azure/artifact-signing/quickstart).
- The Basic account is about $9.99 USD per month and includes 5,000 signatures.
- Microsoft must verify your identity. This can take 1 to 30 business days.
- A standard certificate builds SmartScreen trust over time. New releases can still show a warning at first. An EV certificate gives faster trust but costs much more and needs a hardware token.

## 1. Create the Azure resources

1. In the Azure portal, register the `Microsoft.CodeSigning` resource provider.
2. Create an **Artifact Signing Account**. Copy its name and endpoint from the overview page.
3. Complete **Identity validation** in the Azure portal.
4. Create a **Public Trust** certificate profile. Copy the profile name and the certificate subject from the preview. Use the full subject as the publisher name, for example `CN=Your Name, O=Your Organization, C=US`.

## 2. Create the signing login

1. In Microsoft Entra ID, create an **App registration**. Copy the tenant ID and application (client) ID.
2. Create a client secret. Copy the secret value.
3. On the Artifact Signing account, assign the role **Artifact Signing Certificate Profile Signer** to the app registration.

## 3. Add GitHub repository secrets

Open the GitHub repository settings, then **Secrets and variables > Actions**. Add these repository secrets:

| Secret | Value |
| --- | --- |
| `AZURE_TENANT_ID` | Entra tenant ID |
| `AZURE_CLIENT_ID` | App registration client ID |
| `AZURE_CLIENT_SECRET` | Client secret value |
| `AZURE_SIGNING_ENDPOINT` | Account endpoint, for example `https://eus.codesigning.azure.net` |
| `AZURE_SIGNING_ACCOUNT_NAME` | Artifact Signing account name |
| `AZURE_SIGNING_CERTIFICATE_PROFILE_NAME` | Certificate profile name |
| `AZURE_SIGNING_PUBLISHER_NAME` | Certificate subject, for example `CN=Your Name, O=Your Organization, C=US` |

Do not put these values in a file in the repository.

## 4. Publish a signed release

Version 0.1.0 is unsigned. Publish a newer signed version, for example 0.1.1.

1. Change `version` in `package.json`.
2. Commit and push the change to `main`.
3. Create and push a matching tag, for example `v0.1.1`.

The **Publish Windows Release** GitHub Actions workflow runs tests, builds the app, signs it with Azure, and publishes the release. The workflow fails instead of publishing an unsigned build.

For a local signed publish, set the same seven variables from the table in your terminal, then run:

```sh
npm run publish:win
```

`npm run publish:win` fails when code signing is not configured. `npm run package:win` still makes an unsigned local test build when those variables are unset.
