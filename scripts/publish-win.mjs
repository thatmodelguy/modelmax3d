import { spawnSync } from 'node:child_process';

const env = { ...process.env, REQUIRE_CODE_SIGNING: '1' };

function run(command, args) {
  const result = spawnSync(command, args, {
    stdio: 'inherit',
    env,
    shell: process.platform === 'win32',
  });
  if (result.error) throw result.error;
  if (result.status !== 0) process.exit(result.status ?? 1);
}

run('npm', ['run', 'build']);
run('npx', [
  'electron-builder',
  '--win',
  '--x64',
  '--publish',
  'always',
  '--config',
  'electron-builder.config.cjs',
]);
