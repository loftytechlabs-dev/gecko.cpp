import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);

export function loadGeckoAddon() {
  const candidates = [
    path.resolve(import.meta.dirname, 'build/Release/gecko_node.node'),
    path.resolve(import.meta.dirname, '../../build/gecko_node.node'),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return require(c);
  }
  throw new Error(
    'Native Gecko N-API addon not built. Build it with node-gyp or run the standalone Gecko binary (`gecko serve`).'
  );
}
