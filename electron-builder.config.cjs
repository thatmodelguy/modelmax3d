const pkg = require('./package.json');

const AZURE_SIGNING_FIELDS = [
  ['publisherName', 'AZURE_SIGNING_PUBLISHER_NAME'],
  ['endpoint', 'AZURE_SIGNING_ENDPOINT'],
  ['certificateProfileName', 'AZURE_SIGNING_CERTIFICATE_PROFILE_NAME'],
  ['codeSigningAccountName', 'AZURE_SIGNING_ACCOUNT_NAME'],
];
const AZURE_AUTH_FIELDS = ['AZURE_TENANT_ID', 'AZURE_CLIENT_ID', 'AZURE_CLIENT_SECRET'];

function envValue(name) {
  const value = process.env[name];
  return typeof value === 'string' ? value.trim() : '';
}

function missingNames(names) {
  return names.filter((name) => !envValue(name));
}

const config = { ...pkg.build, win: { ...pkg.build.win } };
const azureValues = Object.fromEntries(
  AZURE_SIGNING_FIELDS.map(([key, envName]) => [key, envValue(envName)]),
);
const hasAzureSigning = AZURE_SIGNING_FIELDS.some(([, envName]) => Boolean(envValue(envName)));
const requireSigning = envValue('REQUIRE_CODE_SIGNING') === '1';

if (hasAzureSigning || requireSigning) {
  const missing = [
    ...missingNames(AZURE_SIGNING_FIELDS.map(([, envName]) => envName)),
    ...missingNames(AZURE_AUTH_FIELDS),
  ];
  if (missing.length > 0) {
    throw new Error(`Azure code signing is not configured. Set these environment variables: ${missing.join(', ')}`);
  }
  config.win.azureSignOptions = azureValues;
  config.forceCodeSigning = true;
}

module.exports = config;
